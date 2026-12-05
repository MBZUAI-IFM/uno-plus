"""Direct-expert LoRA tied to the routed experts' shared adapter (model.lora_tie_direct_routed), on CPU."""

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
from torch import nn

from xllm.lora import disable_lora, lora_runtime
from xllm.lora_sharded import (
    SharedLoRAExpert,
    TiedDirectExpertLoRA,
    apply_lora,
    needs_tp_grad_sum,
    sum_tp_replicated_lora_grads,
)
from xllm.modules.moe.moe import NormalizedMoE

from tiny_transformer import build_tiny_mova, cpu_ops

TARGETS = "fc1,fc2,fc3,experts"
MODEL_DIM, INTER_DIM, NUM_EXPERTS, TOPK, RANK = 8, 6, 4, 2, 2


class _IdentityNorm(nn.Module):
    gather_input = False

    def forward(self, x):
        return x


def _layer(seed, tie):
    """A MoE layer (direct expert + routed experts) wrapped like a transformer block: moe.fc*, moe.experts."""
    torch.manual_seed(seed)
    moe = NormalizedMoE(
        MODEL_DIM, INTER_DIM, NUM_EXPERTS, TOPK, num_shared_experts=1,
        expert_backend="sequential", router_score_func="softmax", init_mode="he",
    ).double()
    moe.norm = _IdentityNorm()
    moe.requires_grad_(False)
    layer = nn.Module()
    layer.moe = moe
    apply_lora(layer, RANK, 2.0 * RANK, 0.0, TARGETS, expert_mode="shared", tie_direct_routed=tie)
    return layer


def _adapter_values(generator):
    """Full-rank adapter per projection index: (A [rank, in], B [out, rank])."""
    shapes = {
        1: ((RANK, MODEL_DIM), (INTER_DIM, RANK)),
        3: ((RANK, MODEL_DIM), (INTER_DIM, RANK)),
        2: ((RANK, INTER_DIM), (MODEL_DIM, RANK)),
    }
    return {
        index: (
            torch.randn(a_shape, generator=generator, dtype=torch.double) * 0.5,
            torch.randn(b_shape, generator=generator, dtype=torch.double) * 0.5,
        )
        for index, (a_shape, b_shape) in shapes.items()
    }


def _routed_lora(layer):
    return {n: p for n, p in layer.moe.experts.named_parameters() if n.startswith("lora_")}


def _set_routed(layer, values):
    with torch.no_grad():
        for index, (a, b) in values.items():
            getattr(layer.moe.experts, f"lora_a{index}").copy_(a)
            getattr(layer.moe.experts, f"lora_b{index}").copy_(b)


def _set_direct_untied(layer, values):
    with torch.no_grad():
        for index, (a, b) in values.items():
            direct = getattr(layer.moe, f"fc{index}")
            direct.lora_a.copy_(a)
            direct.lora_b.copy_(b)


def _run(layer, x, grad, mask):
    x = x.clone().requires_grad_(True)
    with lora_runtime(layer, mask=mask):
        out, _ = layer.moe(x, torch.zeros_like(x))
    (out * grad).sum().backward()
    return out.detach(), x.grad.detach()


# --------------------------------------------------------------------------
# Layout and validation
# --------------------------------------------------------------------------


def test_tied_layout_on_tiny_model():
    model = build_tiny_mova(lora_targets=TARGETS, lora_expert_mode="shared", lora_tie_direct_routed=True)
    names = [name for name, _ in model.named_parameters()]
    # Dense layer 0 keeps its own FFN adapters; the two MoVA layers have no direct-expert adapter of their own.
    assert "layers.0.nffn.fc1.lora_a" in names
    for layer_id in (1, 2):
        layer = model.layers[layer_id]
        for attr in ("fc1", "fc2", "fc3"):
            assert type(getattr(layer.moe, attr)).__name__ == "TiedDirectExpertLoRA"
            assert not any(n.startswith(f"layers.{layer_id}.moe.{attr}.lora") for n in names), attr
        assert isinstance(layer.moe.experts, SharedLoRAExpert)
        routed = [n for n in names if n.startswith(f"layers.{layer_id}.moe.experts.lora")]
        assert len(routed) == 6
        assert all(needs_tp_grad_sum(p) for n, p in model.named_parameters() if n in routed)
    tied_modules = [n for n, m in model.named_modules() if isinstance(m, TiedDirectExpertLoRA)]
    assert len(tied_modules) == 6  # 2 MoVA layers x fc1/fc2/fc3

    untied = build_tiny_mova(lora_targets=TARGETS, lora_expert_mode="shared")
    untied_names = {name for name, _ in untied.named_parameters()}
    assert set(names) == untied_names - {
        f"layers.{layer_id}.moe.{attr}.lora_{ab}"
        for layer_id in (1, 2) for attr in ("fc1", "fc2", "fc3") for ab in ("a", "b")
    }


def test_tying_needs_routed_adapter_and_projection_targets():
    with pytest.raises(ValueError, match="experts"):
        _bad = nn.Module()
        _bad.moe = _layer(0, tie=False).moe
        apply_lora(_bad, RANK, 4.0, 0.0, "fc1,fc2,fc3", expert_mode="shared", tie_direct_routed=True)
    with pytest.raises((AssertionError, ValueError)):
        build_tiny_mova(lora_targets="wq,experts", lora_expert_mode="shared", lora_tie_direct_routed=True)
    with pytest.raises((AssertionError, ValueError)):
        build_tiny_mova(lora_targets="wq,fc1,fc2,fc3", lora_expert_mode="shared", lora_tie_direct_routed=True)


def test_tied_model_forward_backward_reaches_the_routed_adapter():
    model = build_tiny_mova(lora_targets=TARGETS, lora_expert_mode="shared", lora_tie_direct_routed=True)
    tokens = torch.tensor([[1, 5, 9, 12, 3, 7]])
    with cpu_ops(), torch.enable_grad():
        logits, _, _ = model(tokens, False)
        logits.float().pow(2).sum().backward()
    for layer_id in (1, 2):
        for name, param in model.layers[layer_id].moe.experts.named_parameters():
            if name.startswith("lora_"):
                assert param.grad is not None and param.grad.abs().max() > 0, (layer_id, name)


# --------------------------------------------------------------------------
# TP=1: tied == two independent adapters holding the same values, gradients add up
# --------------------------------------------------------------------------


@pytest.mark.parametrize("use_mask", [False, True])
def test_tied_equals_independent_adapters_with_equal_values(use_mask):
    generator = torch.Generator().manual_seed(1234)
    x = torch.rand(2, 6, MODEL_DIM, generator=generator, dtype=torch.double) + 0.1
    grad = torch.randn(2, 6, MODEL_DIM, generator=generator, dtype=torch.double)
    mask = (torch.rand(2, 6, generator=generator) > 0.4).float() if use_mask else None
    values = _adapter_values(generator)

    untied = _layer(7, tie=False)
    tied = _layer(7, tie=True)
    _set_routed(untied, values)
    _set_direct_untied(untied, values)
    _set_routed(tied, values)

    with torch.no_grad(), disable_lora(tied):
        base_out, _ = tied.moe(x, torch.zeros_like(x))
    out_untied, xgrad_untied = _run(untied, x, grad, mask)
    out_tied, xgrad_tied = _run(tied, x, grad, mask)

    # Not vacuous: the adapters change the output, and the direct path contributes on its own.
    assert (out_tied - base_out).abs().max() > 1e-3
    torch.testing.assert_close(out_tied, out_untied, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(xgrad_tied, xgrad_untied, rtol=1e-10, atol=1e-12)
    for index in (1, 2, 3):
        direct = getattr(untied.moe, f"fc{index}")
        for ab in ("a", "b"):
            expected = getattr(direct, f"lora_{ab}").grad + getattr(untied.moe.experts, f"lora_{ab}{index}").grad
            actual = getattr(tied.moe.experts, f"lora_{ab}{index}").grad
            assert getattr(direct, f"lora_{ab}").grad.abs().max() > 0
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12, msg=f"lora_{ab}{index}")


# --------------------------------------------------------------------------
# TP=2 (gloo): tied adapter vs the TP=1 result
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


def _gloo_all_gather_into_tensor(output, input_, group=None, **kwargs):
    parts = [torch.empty_like(input_) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, input_.contiguous(), group=group)
    output.copy_(torch.stack(parts))


def _gloo_reduce_scatter_tensor(output, input_, group=None, **kwargs):
    reduced = input_.clone().contiguous()
    dist.all_reduce(reduced, group=group)
    output.copy_(reduced[dist.get_rank(group)])


def _copy_shard(local, full, rank, world_size, dim):
    size = full.shape[dim] // world_size
    shard = full.narrow(dim, rank * size, size)
    assert tuple(local.shape) == tuple(shard.shape), (tuple(local.shape), tuple(shard.shape))
    local.copy_(shard)


def _tp_case(rank, world_size, *, use_mask, skew_routing):
    generator = torch.Generator().manual_seed(4321)
    x_full = torch.rand(2, 6, MODEL_DIM, generator=generator, dtype=torch.double) + 0.1
    grad_full = torch.randn(2, 6, MODEL_DIM, generator=generator, dtype=torch.double)
    mask = (torch.rand(2, 6, generator=generator) > 0.4).float() if use_mask else None
    values = _adapter_values(generator)

    # TP=1 reference of the tied layer, computed locally on every rank.
    _set_model_parallel(1, 0, None)
    ref = _layer(7, tie=True)
    with torch.no_grad():
        if skew_routing:
            # Every token picks experts 0 and 1, which live on TP rank 0: rank 1 gets no routed slots.
            signs = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.double).unsqueeze(1)
            ref.moe.router.weight.copy_(
                signs + 0.1 * torch.randn(NUM_EXPERTS, MODEL_DIM, generator=generator, dtype=torch.double)
            )
    _set_routed(ref, values)
    ref_out, ref_xgrad = _run(ref, x_full, grad_full, mask)
    ref_grads = {n: p.grad.detach().clone() for n, p in _routed_lora(ref).items()}

    _set_model_parallel(world_size, rank, dist.group.WORLD)
    layer = _layer(100 + rank, tie=True)  # different per-rank init, replaced below
    moe, ref_moe = layer.moe, ref.moe
    sl = slice(rank * MODEL_DIM // world_size, (rank + 1) * MODEL_DIM // world_size)
    with torch.no_grad():
        moe.router.weight.copy_(ref_moe.router.weight[:, sl])
        n_local = moe.n_local_experts
        for index in (1, 2, 3):
            getattr(moe.experts.base_layer, f"weight{index}").copy_(
                getattr(ref_moe.experts.base_layer, f"weight{index}")[rank * n_local:(rank + 1) * n_local]
            )
        # Direct expert: fc1/fc3 are RowParallel (input dim sharded), fc2 is ColumnParallel (output dim sharded).
        _copy_shard(moe.fc1.base_layer.weight, ref_moe.fc1.base_layer.weight, rank, world_size, dim=1)
        _copy_shard(moe.fc3.base_layer.weight, ref_moe.fc3.base_layer.weight, rank, world_size, dim=1)
        _copy_shard(moe.fc2.base_layer.weight, ref_moe.fc2.base_layer.weight, rank, world_size, dim=0)
    _set_routed(layer, values)
    out, xgrad = _run(layer, x_full[..., sl], grad_full[..., sl], mask)
    assert sum_tp_replicated_lora_grads(layer) == 6

    # The router computes its logits in fp32, so TP=1 and TP=2 differ by fp32 rounding of the routing scores.
    tol = dict(rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out, ref_out[..., sl], **tol)
    torch.testing.assert_close(xgrad, ref_xgrad[..., sl], **tol)
    for name, param in _routed_lora(layer).items():
        torch.testing.assert_close(param.grad, ref_grads[name], msg=name, **tol)
        _assert_replicated(param.grad, world_size)

    optimizer = torch.optim.SGD(list(_routed_lora(layer).values()), lr=0.1)
    optimizer.step()
    for name, param in _routed_lora(layer).items():
        _assert_replicated(param.detach(), world_size)


def _tp_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        backend="gloo", init_method=f"file://{rendezvous}", rank=rank,
        world_size=world_size, timeout=timedelta(seconds=60),
    )
    try:
        # gloo lacks the tensor collectives the TP ops use; same semantics from all_gather / all_reduce.
        with patch.object(dist, "all_gather_into_tensor", _gloo_all_gather_into_tensor), \
                patch.object(dist, "reduce_scatter_tensor", _gloo_reduce_scatter_tensor):
            for use_mask in (True, False):
                for skew_routing in (False, True):
                    _tp_case(rank, world_size, use_mask=use_mask, skew_routing=skew_routing)
                    dist.barrier()
    finally:
        dist.destroy_process_group()


def test_tp2_tied_adapter_matches_tp1():
    world_size = 2
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-tied-direct-routed-lora-")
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
                pytest.fail("TP=2 tied LoRA workers timed out (collective hang?)")
    finally:
        if os.path.exists(rendezvous):
            os.unlink(rendezvous)


# K2-Horizon-375B layout: plain K2 MoE layers (no MoVA value experts, partial RoPE, no attention
# gate). The tie lives in NormalizedMoE, so TransformerMoEBlock must get it as well.
K2MOE = dict(num_values=0, num_activated_values=0, head_dim=8, rope_head_dim=4, apply_attn_gate=False)
ALL_TARGETS = "wq,wk,wv,wo,fc1,fc2,fc3,experts"


def test_tied_layout_on_tiny_k2moe_model():
    model = build_tiny_mova(lora_targets=ALL_TARGETS, lora_expert_mode="shared",
                            lora_tie_direct_routed=True, **K2MOE)
    names = [name for name, _ in model.named_parameters()]
    assert "layers.0.nffn.fc1.lora_a" in names  # dense layer keeps its own FFN adapters
    for layer_id in (1, 2):
        layer = model.layers[layer_id]
        assert type(layer).__name__ == "TransformerMoEBlock"
        for attr in ("fc1", "fc2", "fc3"):
            assert type(getattr(layer.moe, attr)).__name__ == "TiedDirectExpertLoRA"
            assert not any(n.startswith(f"layers.{layer_id}.moe.{attr}.lora") for n in names), attr
        assert isinstance(layer.moe.experts, SharedLoRAExpert)
        assert len([n for n in names if n.startswith(f"layers.{layer_id}.moe.experts.lora")]) == 6
    tokens = torch.tensor([[1, 5, 9, 12, 3, 7]])
    with cpu_ops(), torch.enable_grad():
        logits, _, _ = model(tokens, False)
        logits.float().pow(2).sum().backward()
    for layer_id in (1, 2):
        for name, param in model.layers[layer_id].moe.experts.named_parameters():
            if name.startswith("lora_"):
                assert param.grad is not None and torch.isfinite(param.grad).all(), (layer_id, name)
                assert param.grad.abs().max() > 0, (layer_id, name)
