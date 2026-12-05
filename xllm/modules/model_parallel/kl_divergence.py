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
    sum_exp_logits = sum_exp_logits.clamp_min(
        torch.finfo(sum_exp_logits.dtype).tiny
    )
    return shifted_logits - sum_exp_logits.log().unsqueeze(-1)


class VocabParallelKL(torch.autograd.Function):
    """Exact full-vocabulary KL with vocab-sharded logits and an explicit backward."""

    @staticmethod
    def forward(
        ctx: Any,
        student_logits: Tensor,
        teacher_logits: Tensor,
        reverse: bool,
        fp32: bool,
    ) -> Tensor:
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                "Student and teacher logits must have identical local shapes, got "
                f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}."
            )
        if not student_logits.is_floating_point() or not teacher_logits.is_floating_point():
            raise TypeError("VocabParallelKL requires floating-point logits.")

        student_dtype = student_logits.dtype
        compute_dtype = torch.float32 if fp32 else student_dtype
        student = student_logits.to(dtype=compute_dtype)
        teacher = teacher_logits.detach().to(dtype=compute_dtype)

        student_log_probs = _global_log_softmax(student)
        teacher_log_probs = _global_log_softmax(teacher)
        support_mask = torch.isfinite(student_log_probs) & torch.isfinite(
            teacher_log_probs
        )
        student_log_probs_safe = torch.where(
            support_mask,
            student_log_probs,
            torch.zeros_like(student_log_probs),
        )
        teacher_log_probs_safe = torch.where(
            support_mask,
            teacher_log_probs,
            torch.zeros_like(teacher_log_probs),
        )
        student_probs = torch.where(
            support_mask,
            student_log_probs_safe.exp(),
            torch.zeros_like(student_log_probs_safe),
        )
        teacher_probs = torch.where(
            support_mask,
            teacher_log_probs_safe.exp(),
            torch.zeros_like(teacher_log_probs_safe),
        )

        log_ratio = student_log_probs_safe - teacher_log_probs_safe
        if reverse:
            local_kl = (student_probs * log_ratio).sum(dim=-1)
        else:
            local_kl = (-teacher_probs * log_ratio).sum(dim=-1)
        global_kl = local_kl.contiguous()
        if get_model_parallel_world_size() > 1:
            torch.distributed.all_reduce(
                global_kl,
                op=torch.distributed.ReduceOp.SUM,
                group=get_model_parallel_group(),
            )

        if reverse:
            local_gradient = student_probs * (
                log_ratio - global_kl.unsqueeze(-1)
            )
        else:
            local_gradient = student_probs - teacher_probs
        local_gradient = torch.where(
            support_mask,
            local_gradient,
            torch.zeros_like(local_gradient),
        )

        ctx.save_for_backward(local_gradient)
        ctx.student_dtype = student_dtype
        return global_kl

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        (local_gradient,) = ctx.saved_tensors
        student_gradient = local_gradient * grad_output.unsqueeze(-1).to(
            local_gradient.dtype
        )
        return student_gradient.to(ctx.student_dtype), None, None, None


def vocab_parallel_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    reverse: bool = False,
    fp32: bool = True,
) -> Tensor:
    """Return KL over the full sharded vocabulary with a detached teacher.

    ``reverse=False`` computes KL(teacher.detach() || student).
    ``reverse=True`` computes KL(student || teacher.detach()).
    """
    return VocabParallelKL.apply(
        student_logits,
        teacher_logits,
        bool(reverse),
        bool(fp32),
    )
