from typing import Any

import torch
from torch import Tensor

from xllm.distributed import (
    get_model_parallel_group,
    get_model_parallel_world_size,
)


def _global_log_softmax(logits: Tensor) -> Tensor:
    """Return this vocab shard's rows of a full-vocabulary log softmax."""
    logits_max = logits.amax(dim=-1)
    if get_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(
            logits_max,
            op=torch.distributed.ReduceOp.MAX,
            group=get_model_parallel_group(),
        )

    shifted_logits = logits - logits_max.unsqueeze(-1)
    exp_logits = shifted_logits.exp()
    sum_exp_logits = exp_logits.sum(dim=-1)
    if get_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(
            sum_exp_logits,
            op=torch.distributed.ReduceOp.SUM,
            group=get_model_parallel_group(),
        )
    return shifted_logits - sum_exp_logits.log().unsqueeze(-1)


class VocabParallelTotalVariation(torch.autograd.Function):
    """Exact probability L1 with vocab-sharded logits and an explicit backward."""

    @staticmethod
    def forward(
        ctx: Any,
        source_logits: Tensor,
        target_logits: Tensor,
        fp32: bool,
    ) -> Tensor:
        if source_logits.shape != target_logits.shape:
            raise ValueError(
                "Source and target logits must have identical local shapes, got "
                f"{tuple(source_logits.shape)} and {tuple(target_logits.shape)}."
            )
        if not source_logits.is_floating_point() or not target_logits.is_floating_point():
            raise TypeError(
                "VocabParallelTotalVariation requires floating-point logits."
            )

        source_dtype = source_logits.dtype
        compute_dtype = torch.float32 if fp32 else source_dtype
        source = source_logits.to(dtype=compute_dtype)
        target = target_logits.detach().to(dtype=compute_dtype)

        source_probs = _global_log_softmax(source).exp()
        target_probs = _global_log_softmax(target).exp()
        probability_difference = source_probs - target_probs
        local_sign = probability_difference.sign()

        local_tv = probability_difference.abs().sum(dim=-1)
        global_tv = local_tv.contiguous()
        if get_model_parallel_world_size() > 1:
            torch.distributed.all_reduce(
                global_tv,
                op=torch.distributed.ReduceOp.SUM,
                group=get_model_parallel_group(),
            )

        local_softmax_correction = (source_probs * local_sign).sum(dim=-1)
        global_softmax_correction = local_softmax_correction.contiguous()
        if get_model_parallel_world_size() > 1:
            torch.distributed.all_reduce(
                global_softmax_correction,
                op=torch.distributed.ReduceOp.SUM,
                group=get_model_parallel_group(),
            )

        local_gradient = source_probs * (
            local_sign - global_softmax_correction.unsqueeze(-1)
        )
        ctx.save_for_backward(local_gradient)
        ctx.source_dtype = source_dtype
        return global_tv

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        (local_gradient,) = ctx.saved_tensors
        source_gradient = local_gradient * grad_output.unsqueeze(-1).to(
            local_gradient.dtype
        )
        return source_gradient.to(ctx.source_dtype), None, None


def vocab_parallel_total_variation(
    source_logits: Tensor,
    target_logits: Tensor,
    *,
    fp32: bool = True,
) -> Tensor:
    """Return full-vocabulary probability L1 with a detached target."""
    return VocabParallelTotalVariation.apply(
        source_logits,
        target_logits,
        bool(fp32),
    )
