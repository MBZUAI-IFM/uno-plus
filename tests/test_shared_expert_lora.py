"""Shared LoRA across MoVA experts (model.lora_expert_mode=shared), on CPU."""

import importlib
import os
import tempfile
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

import xllm.lora_sharded as lora_sharded
from xllm.config import ModelConf
from xllm.lora import disable_lora, lora_runtime
from xllm.lora_sharded import (
    SharedLoRAExpert,
    SharedLoRAGroupRowParallelLinear,
    check_tp_replicated_lora_params,
    needs_tp_grad_sum,
    sum_tp_replicated_lora_grads,
)
from xllm.modules.moe.expert import Expert
from xllm.modules.moe.moe import NormalizedMoE
from xllm.parameter_layout import is_tensor_parallel_replicated

from tiny_transformer import build_tiny_mova, cpu_ops

SHARED_FFN_TARGETS = "wq,wk,wv,wo,fc1,fc2,fc3,experts"

# Parameters of one MoVA layer of build_tiny_mova() as built before
# lora_expert_mode existed; per_expert mode must keep building exactly these.
PER_EXPERT_LAYER_PARAMS = [
    ("norm.weight", (32,)),
    ("mova.router.weight", (4, 32)),
    ("mova.wq.lora_a", (4, 32)),
    ("mova.wq.lora_b", (32, 4)),
    ("mova.wq.base_layer.weight", (32, 32)),
    ("mova.wk.lora_a", (4, 32)),
    ("mova.wk.lora_b", (16, 4)),
    ("mova.wk.base_layer.weight", (16, 32)),
    ("mova.wv.lora_a", (4, 4, 32)),
    ("mova.wv.lora_b", (4, 16, 4)),
    ("mova.wv.base_layer.weight", (4, 16, 32)),
    ("mova.wo.lora_a", (4, 32)),
    ("mova.wo.lora_b", (32, 4)),
    ("mova.wo.base_layer.weight", (32, 32)),
    ("moe.norm.weight", (32,)),
    ("moe.router.weight", (4, 32)),
    ("moe.experts.weight1", (4, 16, 32)),
    ("moe.experts.weight2", (4, 32, 16)),
    ("moe.experts.weight3", (4, 16, 32)),
    ("moe.fc1.lora_a", (4, 32)),
    ("moe.fc1.lora_b", (16, 4)),
    ("moe.fc1.base_layer.weight", (16, 32)),
    ("moe.fc2.lora_a", (4, 16)),
    ("moe.fc2.lora_b", (32, 4)),
    ("moe.fc2.base_layer.weight", (32, 16)),
    ("moe.fc3.lora_a", (4, 32)),
    ("moe.fc3.lora_b", (16, 4)),
    ("moe.fc3.base_layer.weight", (16, 32)),
]
PER_EXPERT_LAYER_LORA_TYPES = {
    "mova.wq": "ShardedLoRAColumnParallelLinear",
    "mova.wk": "ShardedLoRAColumnParallelLinear",
    "mova.wv": "ShardedLoRAGroupRowParallelLinear",
    "mova.wo": "ShardedLoRARowParallelLinear",
    "moe.experts": "Expert",
    "moe.fc1": "ShardedLoRARowParallelLinear",
    "moe.fc2": "ShardedLoRAColumnParallelLinear",
    "moe.fc3": "ShardedLoRARowParallelLinear",
}


def _layer_params(model, layer_id):
    prefix = f"layers.{layer_id}."
    return [
        (name[len(prefix):], tuple(param.shape))
        for name, param in model.named_parameters()
        if name.startswith(prefix)
    ]


def _layer_types(model, layer_id):
    layer = model.layers[layer_id]
    return {name: type(layer.get_submodule(name)).__name__ for name in PER_EXPERT_LAYER_LORA_TYPES}


# --------------------------------------------------------------------------
# Model layout
# --------------------------------------------------------------------------
def test_per_expert_mode_builds_unchanged_layout():
    default = build_tiny_mova(seed=0)
    explicit = build_tiny_mova(seed=0, lora_expert_mode="per_expert")
    for model in (default, explicit):
        assert len(list(model.named_parameters())) == 82
        for layer_id in (1, 2):
            assert _layer_params(model, layer_id) == PER_EXPERT_LAYER_PARAMS
            assert _layer_types(model, layer_id) == PER_EXPERT_LAYER_LORA_TYPES
        assert not any(needs_tp_grad_sum(p) for p in model.parameters())
    state, other = default.state_dict(), explicit.state_dict()
    assert list(state) == list(other)
    for key in state:
        assert torch.equal(state[key], other[key]), key


def test_shared_mode_layouts():
    value_only = build_tiny_mova(seed=0, lora_expert_mode="shared")
    params = dict(_layer_params(value_only, 1))
    assert params["mova.wv.lora_a"] == (4, 32)
    assert params["mova.wv.lora_b"] == (16, 4)
    types = _layer_types(value_only, 1)
    assert types["mova.wv"] == "SharedLoRAGroupRowParallelLinear"
    assert types["moe.experts"] == "Expert"
    assert [n for n, _ in _layer_params(value_only, 1)] == [
        n for n, _ in PER_EXPERT_LAYER_PARAMS
    ]

    with_ffn = build_tiny_mova(seed=0, lora_expert_mode="shared", lora_targets=SHARED_FFN_TARGETS)
    params = dict(_layer_params(with_ffn, 1))
    assert params["moe.experts.base_layer.weight1"] == (4, 16, 32)
    for index, shape in ((1, ((4, 32), (16, 4))), (3, ((4, 32), (16, 4))), (2, ((4, 16), (32, 4)))):
        assert params[f"moe.experts.lora_a{index}"] == shape[0]
        assert params[f"moe.experts.lora_b{index}"] == shape[1]
    experts = with_ffn.layers[1].moe.experts
    assert isinstance(experts, SharedLoRAExpert)
    for name, param in experts.named_parameters():
        is_lora = ".lora_" in f".{name}"
        assert param.requires_grad == is_lora
        assert needs_tp_grad_sum(param) == is_lora
        assert is_tensor_parallel_replicated(param) == is_lora
    # The value adapter keeps the per-expert replication semantics (unmarked).
    assert not any(needs_tp_grad_sum(p) for p in with_ffn.layers[1].mova.parameters())


def test_experts_target_requires_shared_mode():
    with pytest.raises(AssertionError, match="lora_expert_mode=shared"):
        ModelConf(lora_rank=4, lora_targets=SHARED_FFN_TARGETS)
    with pytest.raises(AssertionError):
        ModelConf(lora_rank=4, lora_expert_mode="bogus")
    layer = nn.Module()
    layer.experts = Expert(8, 4, 2, backend="sequential")
    with pytest.raises(ValueError, match="expert_mode='shared'"):
        lora_sharded.apply_lora(layer, rank=2, alpha=2.0, dropout=0.0, target_modules="experts")


def test_all_linear_does_not_wrap_routed_experts():
    layer = nn.Module()
    layer.experts = Expert(8, 4, 2, backend="sequential")
    layer.proj = nn.Linear(4, 4)
    with pytest.raises(ValueError, match="did not match"):
        lora_sharded.apply_lora(
            layer, rank=2, alpha=2.0, dropout=0.0, target_modules="all_linear",
            expert_mode="shared",
        )
    assert type(layer.experts) is Expert


# --------------------------------------------------------------------------
# Value experts: shared adapter == grouped adapter with identical copies
# --------------------------------------------------------------------------
class _GroupRowParallelLinear(nn.Module):
    def __init__(self, num_groups=3, in_features=5, out_features=4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_groups = num_groups
        self.input_is_parallel = True
        self.parallel_output = True
        self.backend = "torch"
        self.weight = nn.Parameter(torch.randn(num_groups, out_features, in_features, dtype=torch.double))

    def forward(self, x, sizes):
        return torch.cat([F.linear(part, weight) for part, weight in zip(x.split(sizes), self.weight)])


def _tp1_value_patches():
    return (
        patch.dict(os.environ, {"MOVA_LORA_GROUPED_BACKEND": "padded"}),
        patch.object(lora_sharded, "get_model_parallel_world_size", return_value=1),
        patch.object(lora_sharded, "get_model_parallel_rank", return_value=0),
        patch.object(lora_sharded, "reduce_from_model_parallel_region", side_effect=lambda x: x),
        patch.object(lora_sharded, "scatter_to_model_parallel_region", side_effect=lambda x: x),
    )


def _run_value(adapter, x, sizes, gradient, **kwargs):
    inp = x.clone().requires_grad_(True)
    adapter.zero_grad(set_to_none=True)
    out = adapter(inp, sizes, **kwargs)
    out.backward(gradient)
    grads = {name: p.grad.detach().clone() for name, p in adapter.named_parameters() if p.grad is not None}
    return out.detach(), inp.grad.detach(), grads


def test_value_shared_matches_grouped_with_identical_copies():
    patches = _tp1_value_patches()
    for p in patches:
        p.start()
    try:
        torch.manual_seed(0)
        base = _GroupRowParallelLinear()
        shared = SharedLoRAGroupRowParallelLinear(base, rank=2, alpha=3.0, dropout=0.0).double()
        grouped = lora_sharded.ShardedLoRAGroupRowParallelLinear(base, rank=2, alpha=3.0, dropout=0.0).double()
        assert tuple(shared.lora_a.shape) == (2, 5) and tuple(shared.lora_b.shape) == (4, 2)
        assert torch.count_nonzero(shared.lora_b) == 0
        with torch.no_grad():
            shared.lora_a.normal_()
            shared.lora_b.normal_()
            grouped.lora_a.copy_(shared.lora_a.expand_as(grouped.lora_a))
            grouped.lora_b.copy_(shared.lora_b.expand_as(grouped.lora_b))

        sizes = [3, 0, 4]
        x = torch.randn(7, 5, dtype=torch.double)
        gradient = torch.randn(7, 4, dtype=torch.double)
        mask = torch.tensor([True, False, True, True, False, False, True])
        active_sizes = [2, 0, 2]
        for kwargs in ({}, {"routed_lora_mask": mask}):
            out_s, gx_s, g_s = _run_value(shared, x, sizes, gradient, **kwargs)
            out_g, gx_g, g_g = _run_value(grouped, x, sizes, gradient, **kwargs)
            torch.testing.assert_close(out_s, out_g)
            torch.testing.assert_close(gx_s, gx_g)
            # The shared gradient is the sum of the per-copy gradients.
            torch.testing.assert_close(g_s["lora_a"], g_g["lora_a"].sum(0))
            torch.testing.assert_close(g_s["lora_b"], g_g["lora_b"].sum(0))

        dense = _run_value(shared, x, sizes, gradient, routed_lora_mask=mask)
        with torch.no_grad():
            base_out = base(x, sizes)
        torch.testing.assert_close(dense[0][~mask], base_out[~mask])
        assert not torch.allclose(dense[0][mask], base_out[mask])
        shared.sparse_mask_compute = True
        for routed_mask, sizes_active in ((mask, active_sizes), (torch.zeros_like(mask), [0, 0, 0])):
            sparse = _run_value(
                shared, x, sizes, gradient, routed_lora_mask=routed_mask,
                active_group_sizes=sizes_active,
            )
            shared.sparse_mask_compute = False
            reference = _run_value(shared, x, sizes, gradient, routed_lora_mask=routed_mask)
            shared.sparse_mask_compute = True
            torch.testing.assert_close(sparse[0], reference[0])
            torch.testing.assert_close(sparse[1], reference[1])
            for name in reference[2]:
                torch.testing.assert_close(sparse[2][name], reference[2][name])

        shared.lora_mask = torch.ones(7)
        with pytest.raises(RuntimeError, match="routed_lora_mask"):
            shared(x, sizes)
        shared.lora_mask = None
        with disable_lora(shared):
            torch.testing.assert_close(shared(x, sizes), base_out)
    finally:
        for p in reversed(patches):
            p.stop()


# --------------------------------------------------------------------------
# Routed FFN experts: SharedLoRAExpert == hand-written per-slot reference
# --------------------------------------------------------------------------
def _shared_expert(seed=0, model_dim=6, inter_dim=5, num_experts=3, rank=2, alpha=3.0):
    torch.manual_seed(seed)
    base = Expert(model_dim, inter_dim, num_experts, backend="sequential", init_mode="he").double()
    base.requires_grad_(False)
    wrapper = SharedLoRAExpert(base, rank=rank, alpha=alpha, dropout=0.0).double()
    with torch.no_grad():
        for name, param in wrapper.named_parameters():
            if "lora_" in name:
                param.normal_(0.0, 0.5)
    return wrapper


def _reference_expert(x, sizes, base, lora, scaling, mask):
    rows = []
    group_ids = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    for i in range(x.shape[0]):
        g = int(group_ids[i])
        xi = x[i]
        m = mask[i]
        h1 = F.silu(base.weight1[g] @ xi + m * scaling * (lora["lora_b1"] @ (lora["lora_a1"] @ xi)))
        h3 = base.weight3[g] @ xi + m * scaling * (lora["lora_b3"] @ (lora["lora_a3"] @ xi))
        h = h1 * h3
        rows.append(base.weight2[g] @ h + m * scaling * (lora["lora_b2"] @ (lora["lora_a2"] @ h)))
    return torch.stack(rows)


def test_shared_expert_matches_per_slot_reference():
    wrapper = _shared_expert()
    sizes = [2, 0, 3]
    x = torch.randn(5, 6, dtype=torch.double)
    gradient = torch.randn(5, 6, dtype=torch.double)
    for slot_mask in (None, torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.double)):
        inp = x.clone().requires_grad_(True)
        wrapper.zero_grad(set_to_none=True)
        out = wrapper(inp, sizes, slot_lora_mask=slot_mask)
        out.backward(gradient)

        ref_inp = x.clone().requires_grad_(True)
        lora = {
            name: param.detach().clone().requires_grad_(True)
            for name, param in wrapper.named_parameters()
            if name.startswith("lora_")
        }
        mask = torch.ones(5, dtype=torch.double) if slot_mask is None else slot_mask
        ref = _reference_expert(ref_inp, sizes, wrapper.base_layer, lora, wrapper.scaling, mask)
        ref.backward(gradient)
        torch.testing.assert_close(out, ref.detach())
        torch.testing.assert_close(inp.grad, ref_inp.grad)
        for name, param in lora.items():
            torch.testing.assert_close(getattr(wrapper, name).grad, param.grad, msg=name)

        with torch.no_grad():
            base_out = wrapper.base_layer(x, sizes)
        if slot_mask is not None:
            off = slot_mask == 0
            torch.testing.assert_close(out.detach()[off], base_out[off])
            assert not torch.allclose(out.detach()[~off], base_out[~off])

    with torch.no_grad(), disable_lora(wrapper):
        torch.testing.assert_close(wrapper(x, sizes), base_out)
    wrapper.lora_mask = torch.ones(5)
    with pytest.raises(RuntimeError, match="slot_lora_mask"):
        wrapper(x, sizes)


def test_shared_expert_init_is_zero_delta():
    torch.manual_seed(0)
    base = Expert(6, 5, 3, backend="sequential", init_mode="he").double()
    wrapper = SharedLoRAExpert(base, rank=2, alpha=3.0, dropout=0.0).double()
    x = torch.randn(4, 6, dtype=torch.double)
    for index in (1, 2, 3):
        assert torch.count_nonzero(getattr(wrapper, f"lora_b{index}")) == 0
        assert torch.count_nonzero(getattr(wrapper, f"lora_a{index}")) > 0
    torch.testing.assert_close(wrapper(x, [1, 1, 2]), base(x, [1, 1, 2]))


class _IdentityNorm(nn.Module):
    gather_input = False

    def forward(self, x):
        return x


def _tiny_moe(seed, model_dim=8, inter_dim=6, num_experts=4, topk=2, rank=2):
    torch.manual_seed(seed)
    moe = NormalizedMoE(
        model_dim, inter_dim, num_experts, topk, num_shared_experts=0,
        expert_backend="sequential", router_score_func="softmax", init_mode="he",
    ).double()
    moe.norm = _IdentityNorm()
    moe.requires_grad_(False)
    moe.experts = SharedLoRAExpert(moe.experts, rank=rank, alpha=2.0 * rank, dropout=0.0).double()
    return moe


def test_moe_mask_column_matches_unmasked_and_disabled_paths():
    moe = _tiny_moe(0)
    with torch.no_grad():
        for name, param in moe.experts.named_parameters():
            if "lora_" in name:
                param.normal_(0.0, 0.5)
    x = torch.randn(2, 5, 8, dtype=torch.double)
    residual = torch.zeros_like(x)
    with torch.no_grad():
        unmasked, _ = moe(x, residual)
        with lora_runtime(moe, mask=torch.ones(2, 5)):
            all_on, _ = moe(x, residual)
        with lora_runtime(moe, mask=torch.zeros(2, 5)):
            all_off, _ = moe(x, residual)
        with disable_lora(moe):
            base, _ = moe(x, residual)
        mask = torch.tensor([[1, 0, 1, 1, 0], [0, 0, 1, 0, 1]], dtype=torch.float32)
        with lora_runtime(moe, mask=mask):
            mixed, _ = moe(x, residual)
    torch.testing.assert_close(all_on, unmasked)
    torch.testing.assert_close(all_off, base)
    assert not torch.allclose(unmasked, base)
    on = mask.bool()
    torch.testing.assert_close(mixed[on], unmasked[on])
    torch.testing.assert_close(mixed[~on], base[~on])
    with pytest.raises(ValueError, match="does not match token positions"):
        with torch.no_grad(), lora_runtime(moe, mask=torch.ones(2, 4)):
            moe(x, residual)


# --------------------------------------------------------------------------
# Tiny MoVA model in shared mode
# --------------------------------------------------------------------------
@pytest.mark.parametrize("targets", ["wq,wk,wv,wo,fc1,fc2,fc3", SHARED_FFN_TARGETS])
def test_tiny_shared_model_trains_and_masks(targets):
    model = build_tiny_mova(seed=0, lora_expert_mode="shared", lora_targets=targets).train()
    torch.manual_seed(1)
    tokens = torch.randint(3, 60, (2, 16))
    mask = (torch.rand(2, 16) > 0.5).float()
    with cpu_ops():
        logits = model(tokens, False, lora_mask=mask)[0]
        logits.float().square().mean().backward()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable and all(".lora_" in n for n, _ in trainable)
        assert all(p.grad is not None for _, p in trainable)
        ffn = [p for n, p in trainable if ".experts.lora_" in n]
        assert bool(ffn) == ("experts" in targets)
        assert all(torch.count_nonzero(p.grad) > 0 for p in ffn)
        with torch.no_grad():
            zero = model(tokens, False, lora_mask=torch.zeros_like(mask))[0]
            with disable_lora(model):
                base = model(tokens, False)[0]
        torch.testing.assert_close(zero, base)
        assert not torch.allclose(logits.detach(), base)


# --------------------------------------------------------------------------
# TP=2 (gloo): routed-expert all-to-all with the mask column
# --------------------------------------------------------------------------
def _set_model_parallel(world_size, rank, group):
    initialize = importlib.import_module("xllm.distributed.initialize")
    initialize._MODEL_PARALLEL_GROUP = group
    initialize._MODEL_PARALLEL_WORLD_SIZE = world_size
    initialize._MODEL_PARALLEL_RANK = rank


def _assert_replicated(tensor, world_size):
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    for replica in gathered[1:]:
        torch.testing.assert_close(replica, gathered[0], rtol=0.0, atol=0.0)


def _lora_named(moe):
    return {n: p for n, p in moe.experts.named_parameters() if n.startswith("lora_")}


def _tp_case(rank, world_size, *, use_mask, skew_routing):
    dim, num_experts = 8, 4
    generator = torch.Generator().manual_seed(1234)
    x_full = torch.rand(2, 6, dim, generator=generator, dtype=torch.double) + 0.1
    grad_full = torch.randn(2, 6, dim, generator=generator, dtype=torch.double)
    mask = (torch.rand(2, 6, generator=generator) > 0.4).float() if use_mask else None
    lora_values = None

    def run(moe, x, grad):
        x = x.clone().requires_grad_(True)
        with lora_runtime(moe, mask=mask):
            out, _ = moe(x, torch.zeros_like(x))
        (out * grad).sum().backward()
        return out.detach(), x.grad.detach()

    # TP=1 reference, computed locally on every rank.
    _set_model_parallel(1, 0, None)
    ref = _tiny_moe(7)
    lora_values = {n: torch.randn(p.shape, generator=generator, dtype=torch.double) * 0.5
                   for n, p in _lora_named(ref).items()}
    with torch.no_grad():
        if skew_routing:
            # All tokens pick experts 0 and 1, which live on TP rank 0: the
            # experts of rank 1 receive no slots.
            signs = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.double).unsqueeze(1)
            ref.router.weight.copy_(signs + 0.1 * torch.randn(num_experts, dim, generator=generator, dtype=torch.double))
        for name, param in _lora_named(ref).items():
            param.copy_(lora_values[name])
    ref_out, ref_xgrad = run(ref, x_full, grad_full)
    ref_grads = {n: p.grad.detach().clone() for n, p in _lora_named(ref).items()}

    _set_model_parallel(world_size, rank, dist.group.WORLD)
    moe = _tiny_moe(100 + rank)  # different per-rank init; replaced below
    sl = slice(rank * dim // world_size, (rank + 1) * dim // world_size)
    local_experts = slice(rank * moe.n_local_experts, (rank + 1) * moe.n_local_experts)
    with torch.no_grad():
        moe.router.weight.copy_(ref.router.weight[:, sl])
        for index in (1, 2, 3):
            getattr(moe.experts.base_layer, f"weight{index}").copy_(
                getattr(ref.experts.base_layer, f"weight{index}")[local_experts]
            )
        for name, param in _lora_named(moe).items():
            param.copy_(lora_values[name])
    out, xgrad = run(moe, x_full[..., sl], grad_full[..., sl])
    if skew_routing and rank == 1:
        assert all(p.grad is None for p in _lora_named(moe).values())
    assert sum_tp_replicated_lora_grads(moe) == 6

    # The router computes its logits in fp32, so TP=1 and TP=2 differ by
    # fp32 rounding of the routing scores.
    tol = dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out, ref_out[..., sl], **tol)
    torch.testing.assert_close(xgrad, ref_xgrad[..., sl], **tol)
    for name, param in _lora_named(moe).items():
        torch.testing.assert_close(param.grad, ref_grads[name], msg=name, **tol)
        _assert_replicated(param.grad, world_size)

    optimizer = torch.optim.SGD(list(_lora_named(moe).values()), lr=0.1)
    optimizer.step()
    for name, param in _lora_named(moe).items():
        _assert_replicated(param.detach(), world_size)
        torch.testing.assert_close(param.detach(), lora_values[name] - 0.1 * ref_grads[name], **tol)


def _tp_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank,
        world_size=world_size, timeout=timedelta(seconds=60),
    )
    try:
        # The A matrices are broadcast from TP rank 0 at construction.
        _set_model_parallel(world_size, rank, dist.group.WORLD)
        torch.manual_seed(rank)
        wrapper = SharedLoRAExpert(Expert(8, 6, 4, backend="sequential"), 2, 4.0, 0.0)
        for name, param in wrapper.named_parameters():
            if name.startswith("lora_"):
                _assert_replicated(param.detach(), world_size)
        # Debug replica check: passes on identical replicas, flags a drift.
        assert check_tp_replicated_lora_params(wrapper) == {
            "params": 6,
            "elements": sum(p.numel() for n, p in wrapper.named_parameters() if n.startswith("lora_")),
            "mismatched": 0,
        }
        if rank == 1:
            with torch.no_grad():
                wrapper.lora_b2.view(-1)[0] += 1.0
        expected = 1 if rank == 1 else 0
        assert check_tp_replicated_lora_params(wrapper)["mismatched"] == expected
        for use_mask in (True, False):
            for skew_routing in (False, True):
                _tp_case(rank, world_size, use_mask=use_mask, skew_routing=skew_routing)
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_tp2_shared_expert_lora_matches_tp1_and_survives_empty_rank():
    world_size = 2
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-shared-expert-lora-")
    os.close(fd)
    os.unlink(rendezvous)
    context = mp.start_processes(
        _tp_worker, args=(world_size, rendezvous), nprocs=world_size,
        join=False, start_method="spawn",
    )
    try:
        deadline = time.monotonic() + 240
        while not context.join(timeout=5):
            if time.monotonic() > deadline:
                for process in context.processes:
                    process.kill()
                pytest.fail("TP=2 shared expert LoRA workers timed out (collective hang?)")
    finally:
        if os.path.exists(rendezvous):
            os.unlink(rendezvous)
