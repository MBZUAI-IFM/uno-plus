"""Nested FSDP units for frozen LoRA base weights (model.lora_fsdp_nest_frozen)."""

import copy
import functools
import os
import socket

import pytest
import torch
import torch.distributed as dist
from torch import nn

from xllm.lora import LoRALayer
from xllm.lora_sharded import apply_lora, disable_lora
from xllm.config import ModelConf, parse_layer_id_ranges
from xllm.models.transformer import (
    ConfStore,
    TransformerMoVABlock,
    _freeze_skipped_lora_layer,
    wrap_frozen_submodules,
)
from xllm.modules.moe.router import TopKRouter
from xllm.utils import check_local_optimizer_state_layout


SHARED_FFN_TARGETS = "wq,wk,wv,wo,fc1,fc2,fc3,experts"


def _tiny_mova_layer(lora=True, expert_mode="per_expert", targets="wq,wk,wv,wo,fc1,fc2,fc3"):
    cfg = copy.deepcopy(ConfStore["k2mova-36B-a4B"])
    for key, value in dict(
        model_dim=64, num_heads=4, num_kv_heads=2, head_dim=16, rope_head_dim=16,
        num_values=4, num_activated_values=2, num_experts=4, num_activated_experts=2,
        expert_inter_dim=32, efficient_attn=None, moe_expert_backend="torch",
        mova_backend="torch", apply_attn_gate=True, attn_gate_func="softplus",
        fused_block=False, memory_efficient_norm=False,
    ).items():
        setattr(cfg, key, value)
    torch.manual_seed(0)
    layer = TransformerMoVABlock(cfg, 3)
    if lora:
        apply_lora(layer, rank=8, alpha=16, dropout=0.0, target_modules=targets, expert_mode=expert_mode)
    else:
        # What Transformer does for a layer listed in lora_skip_layer_ids.
        _freeze_skipped_lora_layer(layer, train_bias="none")
    return layer


def test_wrap_frozen_submodules_selects_maximal_frozen_subtrees():
    layer = _tiny_mova_layer()
    seen = []

    def fake_wrap(module):
        seen.append(module)
        return module

    wrapped = wrap_frozen_submodules(layer, min_numel=1000, wrap_fn=fake_wrap)
    assert "moe.experts" in wrapped
    assert "mova.wv.base_layer" in wrapped
    assert "mova.wr" in wrapped
    # Small frozen modules (norms, routers) stay in the layer's own unit.
    assert "norm" not in wrapped and "mova.router" not in wrapped
    for module in seen:
        assert not any(p.requires_grad for p in module.parameters())
    # Every trainable tensor stays outside the nested units.
    nested = {id(p) for module in seen for p in module.parameters()}
    trainable = [p for p in layer.parameters() if p.requires_grad]
    assert trainable and all(id(p) not in nested for p in trainable)


def test_wrap_frozen_submodules_nests_shared_expert_base():
    layer = _tiny_mova_layer(expert_mode="shared", targets=SHARED_FFN_TARGETS)
    seen = []
    wrapped = wrap_frozen_submodules(layer, min_numel=1000, wrap_fn=lambda m: seen.append(m) or m)
    # The routed experts now hold trainable shared adapters, so only their
    # frozen base is nested; the adapters stay in the layer's own unit.
    assert "moe.experts" not in wrapped
    assert "moe.experts.base_layer" in wrapped
    assert "mova.wv.base_layer" in wrapped
    nested = {id(p) for module in seen for p in module.parameters()}
    trainable = [p for p in layer.parameters() if p.requires_grad]
    assert trainable and all(id(p) not in nested for p in trainable)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def gloo_single_rank():
    if dist.is_initialized():
        pytest.skip("process group already initialised")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    # _free_port closes its socket before the store binds the port, so anything
    # else on the machine can take it in between and the fixture errors out --
    # measured at 6 of 160 runs with eight copies of this file in parallel.
    # Nothing can hold the port across the handover, so take a fresh one and
    # retry instead.
    for attempt in range(10):
        os.environ["MASTER_PORT"] = str(_free_port())
        try:
            dist.init_process_group("gloo", rank=0, world_size=1)
            break
        except Exception:
            if dist.is_initialized():  # never seen, but do not leak a group
                dist.destroy_process_group()
            if attempt == 9:
                raise
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("expert_mode,targets,num_lora_layers", [
    ("per_expert", "wq,wk,wv,wo,fc1,fc2,fc3", 7),
    ("shared", SHARED_FFN_TARGETS, 8),
])
def test_nested_fsdp_keeps_state_dict_fqns(gloo_single_rank, expert_mode, targets, num_lora_layers):
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    fsdp = functools.partial(FSDP, use_orig_params=True, device_id=torch.device("cpu"))
    results = {}
    for nest in (False, True):
        layer = _tiny_mova_layer(expert_mode=expert_mode, targets=targets)
        expected = ["layers.0." + key for key in layer.state_dict()]
        if nest:
            assert wrap_frozen_submodules(layer, min_numel=0, wrap_fn=fsdp)
        model = fsdp(nn.ModuleDict({"layers": nn.ModuleList([fsdp(layer)])}))
        for full in (False, True):
            state = get_model_state_dict(
                model, options=StateDictOptions(full_state_dict=full, cpu_offload=True)
            )
            assert list(state) == expected

        lora_layers = [m for m in model.modules() if isinstance(m, LoRALayer)]
        assert len(lora_layers) == num_lora_layers
        assert sum(isinstance(m, TopKRouter) for m in model.modules()) == 2
        with disable_lora(model):
            assert all(m.lora_disabled for m in lora_layers)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        for param in params:
            param.grad = torch.ones_like(param)
        optimizer.step()
        optim_state = get_optimizer_state_dict(
            model, optimizer, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
        )
        results[nest] = sorted(optim_state["state"])
        check_local_optimizer_state_layout(optimizer, optimizer.state_dict())
    assert results[False] == results[True]


def test_optimizer_layout_check_rejects_resized_state():
    param = nn.Parameter(torch.zeros(4))
    optimizer = torch.optim.AdamW([param])
    param.grad = torch.ones(4)
    optimizer.step()
    state = optimizer.state_dict()
    check_local_optimizer_state_layout(optimizer, state)
    state["state"][0]["exp_avg"] = torch.zeros(3)
    with pytest.raises(ValueError, match="flat-parameter layout"):
        check_local_optimizer_state_layout(optimizer, state)


def test_model_conf_accepts_nest_frozen_with_skipped_layers():
    cfg = ModelConf(
        num_layers=36, lora_rank=128, lora_skip_layer_ids="12-23", lora_fsdp_nest_frozen=True
    )
    assert parse_layer_id_ranges(cfg.lora_skip_layer_ids, cfg.num_layers) == list(range(12, 24))
    with pytest.raises(AssertionError):
        ModelConf(lora_rank=0, lora_fsdp_nest_frozen=True)
    with pytest.raises(AssertionError):
        ModelConf(lora_rank=128, lora_freeze_base=False, lora_fsdp_nest_frozen=True)


def test_wrap_frozen_submodules_leaves_skipped_layer_whole():
    layer = _tiny_mova_layer(lora=False)
    assert not any(p.requires_grad for p in layer.parameters())
    calls = []
    wrapped = wrap_frozen_submodules(layer, min_numel=0, wrap_fn=lambda m: calls.append(m) or m)
    assert wrapped == [] and calls == []


def test_wrap_frozen_submodules_descends_into_skipped_layer_with_trainable_bias():
    layer = _tiny_mova_layer(lora=False)
    # lora_train_bias=all leaves biases trainable in a skipped layer; such a
    # layer is nested like any other partially trainable one.
    bias = nn.Parameter(torch.zeros(4))
    layer.register_parameter("extra_bias", bias)
    seen = []
    wrapped = wrap_frozen_submodules(layer, min_numel=1000, wrap_fn=lambda m: seen.append(m) or m)
    # With no LoRA inside them, whole attention/MoE subtrees are maximal.
    assert "mova" in wrapped and "moe" in wrapped
    nested = {id(p) for module in seen for p in module.parameters()}
    assert id(bias) not in nested


def test_nested_fsdp_with_lora_skip_layer_ids(gloo_single_rank):
    """A LoRA layer and a skipped (all-frozen) layer side by side, both passed
    through wrap_frozen_submodules as Transformer does: FQNs are preserved,
    the skipped layer stays one FSDP unit, and an optimizer step works."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    fsdp = functools.partial(FSDP, use_orig_params=True, device_id=torch.device("cpu"))
    lora_layer = _tiny_mova_layer(lora=True)
    skipped_layer = _tiny_mova_layer(lora=False)
    expected = [f"layers.0.{k}" for k in lora_layer.state_dict()] + [
        f"layers.1.{k}" for k in skipped_layer.state_dict()
    ]
    assert wrap_frozen_submodules(lora_layer, min_numel=0, wrap_fn=fsdp)
    assert wrap_frozen_submodules(skipped_layer, min_numel=0, wrap_fn=fsdp) == []
    model = fsdp(nn.ModuleDict({"layers": nn.ModuleList([fsdp(lora_layer), fsdp(skipped_layer)])}))

    units = [m for m in model.modules() if isinstance(m, FSDP)]
    skipped_unit = model.layers[1]
    assert isinstance(skipped_unit, FSDP)
    assert not any(isinstance(m, FSDP) for m in skipped_unit.module.modules())
    assert len(units) > 3  # root + two layers + nested frozen units of the LoRA layer

    state = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    assert list(state) == expected

    params = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {
        name.replace("_fsdp_wrapped_module.", "")
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    assert params and all(name.startswith("layers.0.") for name in trainable_names)
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    optim_state = get_optimizer_state_dict(
        model, optimizer, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
    )
    assert optim_state["state"] and all(k.startswith("layers.0.") for k in optim_state["state"])
    check_local_optimizer_state_layout(optimizer, optimizer.state_dict())


def test_nested_fsdp_shared_expert_forward_backward(gloo_single_rank):
    """The shared routed-expert adapter applies its deltas inside the base
    Expert's forward, so it must work when that base is a nested FSDP unit."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from xllm.lora import lora_runtime
    from xllm.lora_sharded import SharedLoRAExpert
    from xllm.modules.moe.moe import NormalizedMoE

    class IdentityNorm(nn.Module):
        gather_input = False

        def forward(self, x):
            return x

    def build():
        torch.manual_seed(0)
        moe = NormalizedMoE(
            16, 8, 4, 2, num_shared_experts=1, expert_backend="sequential",
            router_score_func="softmax", init_mode="he",
        )
        moe.norm = IdentityNorm()
        apply_lora(moe, rank=4, alpha=8, dropout=0.0, target_modules="fc1,fc2,fc3,experts",
                   expert_mode="shared")
        assert isinstance(moe.experts, SharedLoRAExpert)
        with torch.no_grad():
            for name, param in moe.named_parameters():
                if ".lora_" in name:
                    param.normal_(0.0, 0.3)
        return moe

    torch.manual_seed(1)
    x = torch.randn(2, 6, 16)
    mask = (torch.rand(2, 6) > 0.5).float()
    results = []
    for nest in (False, True):
        moe = build()
        fsdp = functools.partial(FSDP, use_orig_params=True, device_id=torch.device("cpu"))
        if nest:
            assert "experts.base_layer" in wrap_frozen_submodules(moe, min_numel=0, wrap_fn=fsdp)
        model = fsdp(moe)
        inp = x.clone().requires_grad_(True)
        with lora_runtime(model, mask=mask):
            out, _ = model(inp, torch.zeros_like(inp))
        out.square().sum().backward()
        grads = {
            name.replace("_fsdp_wrapped_module.", ""): param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        results.append((out.detach(), inp.grad.detach(), grads))
    (out0, xg0, g0), (out1, xg1, g1) = results
    torch.testing.assert_close(out1, out0)
    torch.testing.assert_close(xg1, xg0)
    assert g0.keys() == g1.keys() and any(k.startswith("experts.lora_") for k in g0)
    for key in g0:
        torch.testing.assert_close(g1[key], g0[key], msg=key)
