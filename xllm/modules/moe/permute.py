"""Row permutations for MoE/MoVA dispatch and combine with gather-only backwards
(MOVA_FAST_PERMUTE=1).

``torch.index_select``'s backward is ``index_add_``, which for bf16 runs as a
per-element atomic kernel (indexFuncLargeIndex, ~0.3 ms per call here). For a
permutation the backward is just the inverse gather, and for the top-k
expansion (each token repeated k times) it is an inverse gather plus a sum over
the k copies, so neither needs atomics.
"""
import torch
from torch import Tensor


def inverse_permutation(perm: Tensor) -> Tensor:
    """inv with inv[perm[i]] = i, by one scatter (same values as argsort(perm))."""
    inv = torch.empty_like(perm)
    inv.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype))
    return inv


class _PermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, perm: Tensor, inv: Tensor) -> Tensor:
        ctx.save_for_backward(inv)
        return x.index_select(0, perm)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (inv,) = ctx.saved_tensors
        return grad.index_select(0, inv), None, None


class _ExpandRows(torch.autograd.Function):
    """y = x[sorted // k] for x [N, D], sorted a permutation of N*k slots."""

    @staticmethod
    def forward(ctx, x: Tensor, sorted_slots: Tensor, inv: Tensor, k: int) -> Tensor:
        ctx.save_for_backward(inv)
        ctx.k = k
        return x.index_select(0, torch.div(sorted_slots, k, rounding_mode="floor"))

    @staticmethod
    def backward(ctx, grad: Tensor):
        (inv,) = ctx.saved_tensors
        g = grad.index_select(0, inv)
        return g.view(-1, ctx.k, g.shape[-1]).sum(dim=1), None, None, None


class _SelectUniqueRows(torch.autograd.Function):
    """y = x[idx] for distinct idx; backward zeros + index_copy (no atomics)."""

    @staticmethod
    def forward(ctx, x: Tensor, idx: Tensor) -> Tensor:
        ctx.save_for_backward(idx)
        ctx.n = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad: Tensor):
        (idx,) = ctx.saved_tensors
        out = grad.new_zeros((ctx.n,) + tuple(grad.shape[1:]))
        return out.index_copy_(0, idx, grad.contiguous()), None


def permute_rows(x: Tensor, perm: Tensor, inv: Tensor) -> Tensor:
    return _PermuteRows.apply(x, perm, inv)


def expand_rows(x: Tensor, sorted_slots: Tensor, inv: Tensor, k: int) -> Tensor:
    return _ExpandRows.apply(x, sorted_slots, inv, k)


def select_unique_rows(x: Tensor, idx: Tensor) -> Tensor:
    return _SelectUniqueRows.apply(x, idx)
