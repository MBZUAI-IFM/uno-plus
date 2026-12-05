from typing import Optional, Tuple, List
import math
import torch
from torch import Tensor
from torch.nn import functional as F

import xllm_extension.ops as xllm_ops
from xllm.modules.rotary_positional_embedding import (
    apply_rotary_embedding,
    apply_rotary_embeddings,
)
from xllm.modules.fused_ops import (
    memory_efficient_dropout_fwd,
    memory_efficient_dropout_bwd,
    swift_efficient_attention_fwd,
    swift_efficient_attention_bwd,
    flash_attention_fwd as flash_fwd,
    flash_attention_bwd as flash_bwd,
    multi_group_matmul_fwd,
    multi_group_matmul_bwd,
)
from .distributed import _c2r, _r2c, reduce_scatter


def timenorm_fwd(
    x: Tensor,
    bos_mask: Tensor,
    prev_count: Tensor,
    prev_mean: Tensor,
    prev_var: Tensor,
    gamma: Tensor,
    beta: Tensor,
    num_groups: int,
    beta1: float,
    beta2: float,
    eps: float
):
    gamma = gamma + 1.0
    y, count, mean, var, cummean, cumrstd = xllm_ops.group_timestep_decay_norm_fwd(
        x, bos_mask, prev_count, prev_mean, prev_var, gamma, beta, None, num_groups, beta1, beta2, eps,
    )
    return y, count, mean, var, cummean, cumrstd


def timenorm_bwd(
    y_grad: Tensor,
    mean_grad: Tensor,
    var_grad: Tensor,
    x_or_y: Tensor,
    bos_mask: Tensor,
    prev_count: Tensor,
    prev_mean: Tensor,
    cummean: Tensor,
    cumrstd: Tensor,
    gamma: Tensor,
    beta: Tensor,
    num_groups: int,
    beta1: float,
    beta2: float,
    eps: float,
    memory_efficient: bool
):
    gamma = gamma + 1.0
    x_grad, prev_mean_grad, prev_var_grad, gamma_grad, beta_grad = xllm_ops.group_timestep_decay_norm_bwd(
        y_grad, mean_grad, var_grad, x_or_y, prev_count, bos_mask, cummean, cumrstd, gamma, beta, None,
        num_groups, beta1, beta2, eps, memory_efficient
    )
    return x_grad, prev_mean_grad, prev_var_grad, gamma_grad, beta_grad




def polar_backward(grad: Tensor, output: Tensor) -> Tuple[Tensor, Tensor]:
    grad_conj = torch.conj(grad)
    grad_abs = (grad_conj * torch.sgn(output)).real
    out_mul_1_j = output * 1j
    grad_angle = (grad_conj * out_mul_1_j).real
    return grad_abs, grad_angle




def layernorm_fwd(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    num_groups: int,
    eps: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    xdim = x.shape[-1]
    if weight is not None:
        return xllm_ops.group_layer_norm_fwd_affine(x, xdim, num_groups, weight + 1.0, bias, eps)
    else:
        return xllm_ops.group_layer_norm_fwd(x, xdim, num_groups, eps)


def layernorm_bwd(
    y_grad: Tensor,
    x: Tensor,
    mean: Optional[Tensor],
    rstd: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    num_groups: int,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    xdim = x.shape[-1]
    if weight is not None:
        return xllm_ops.group_layer_norm_bwd_affine(y_grad, x, xdim, num_groups, mean, rstd, weight + 1.0, bias, False)
    else:
        return xllm_ops.group_layer_norm_bwd(y_grad, x, xdim, num_groups, mean, rstd, False), None, None


def rmsnorm_fwd(
    x: Tensor,
    weight: Optional[Tensor],
    num_groups: int,
    eps: float,
) -> Tuple[Tensor, Tensor]:
    xdim = x.shape[-1]
    if weight is not None:
        return xllm_ops.group_rms_norm_fwd_affine(x, xdim, num_groups, weight + 1.0, eps)
    else:
        return xllm_ops.group_rms_norm_fwd(x, xdim, num_groups, eps)


def rmsnorm_bwd(
    y_grad: Tensor,
    x: Tensor,
    rstd: Tensor,
    weight: Optional[Tensor],
    num_groups: int,
) -> Tuple[Tensor, Optional[Tensor]]:
    xdim = x.shape[-1]
    if weight is not None:
        return xllm_ops.group_rms_norm_bwd_affine(y_grad, x, xdim, num_groups, rstd, weight + 1.0, False)
    else:
        return xllm_ops.group_rms_norm_bwd(y_grad, x, xdim, num_groups, rstd, False), None


def layer_or_rmsnorm_fwd(
    x: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    num_groups: int,
    eps: float,
    apply_rmsnorm: bool,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    if apply_rmsnorm:
        x_mean = None
        y, x_invvar = rmsnorm_fwd(x, weight, num_groups, eps)
    else:
        y, x_mean, x_invvar = layernorm_fwd(x, weight, bias, num_groups, eps)

    return y, x_mean, x_invvar


def layer_or_rmsnorm_bwd(
    y_grad: Tensor,
    x: Tensor,
    mean: Optional[Tensor],
    rstd: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    num_groups: int,
    apply_rmsnorm: bool,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    if apply_rmsnorm:
        x_grad, w_grad = rmsnorm_bwd(y_grad, x, rstd, weight, num_groups)
        b_grad = None
    else:
        x_grad, w_grad, b_grad = layernorm_bwd(y_grad, x, mean, rstd, weight, bias, num_groups)

    return x_grad, w_grad, b_grad


def normalize_fwd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    num_heads: int,
    eps: float
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    xdim = x.shape[-1]
    hdim = xdim // num_heads
    z, rstd = xllm_ops.group_rms_norm_fwd(x, xdim, num_heads, eps)
    weight = (weight + 1.0) / math.sqrt(hdim)
    # B x L x 4 x S
    y = z.unsqueeze(2) * weight + bias
    # B x L x 4 x S -> B x L x S
    sq, sk, aq, ak = torch.unbind(y, dim=2)

    return sq, sk, aq, ak, z, rstd


def normalize_bwd(
    sq_grad: Tensor,
    sk_grad: Tensor,
    aq_grad: Tensor,
    ak_grad: Tensor,
    z: Tensor,
    rstd: Optional[Tensor],
    weight: Tensor,
    num_heads: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    xdim = z.shape[-1]
    hdim = xdim // num_heads
    # B x L x S -> B x L x 4 x S
    y_grad = torch.stack([sq_grad, sk_grad, aq_grad, ak_grad], dim=2)
    # 4 x S
    weight = (weight + 1.0) / math.sqrt(hdim)
    grad_bias = y_grad.sum(dim=(0, 1))
    grad_weight = (y_grad * z.unsqueeze(2)).sum(dim=(0, 1)) / math.sqrt(hdim)
    # B x L x S
    z_grad = (y_grad * weight).sum(dim=2)
    x_grad = xllm_ops.group_rms_norm_bwd(z_grad, z, xdim, num_heads, rstd, True)

    return x_grad, grad_weight, grad_bias


def recompute_swift_attention_matrix(
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    q_segment_idx: Optional[Tensor],
    k_segment_idx: Optional[Tensor],
    scale: float,
    dropout: float,
    rng_state: Optional[Tensor]
) -> Tuple[Tensor, Tensor]:
    # set rng state to the state in fwd
    if rng_state is not None:
        assert dropout > 0, dropout
        org_rng_state = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng_state)
    else:
        org_rng_state = None

    attn, w = swift_efficient_attention_fwd(
        xq, xk, xv, q_segment_idx, k_segment_idx, scale, dropout, True, True, True
    )
    if rng_state is not None:
        # reset the original rng state
        assert org_rng_state is not None
        torch.cuda.set_rng_state(org_rng_state)

    return attn, w


def swift_attention_fwd(
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    q_segment_idx: Optional[Tensor],
    k_segment_idx: Optional[Tensor],
    scale: float,
    dropout: float,
    save_attn_matrix: bool
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    rng_state = None if dropout == 0 else torch.cuda.get_rng_state()
    y, w = swift_efficient_attention_fwd(
        xq, xk, xv, q_segment_idx, k_segment_idx, scale, dropout, True, True, save_attn_matrix
    )
    return y, w, rng_state


def swift_attention_bwd(
    y_grad: Tensor,
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    w: Tensor,
    scale: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    return swift_efficient_attention_bwd(y_grad, xq, xk, xv, w, scale, True)


def recompute_flash_attention_lse(
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    cu_seqlens_q: Optional[Tensor],
    cu_seqlens_k: Optional[Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    scale: float,
    dropout: float,
    rng_state: Optional[Tensor]
) -> Tuple[Tensor, Tensor, Tensor]:
    if rng_state is not None:
        assert dropout > 0, dropout
        org_rng_state = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng_state)
    else:
        org_rng_state = None

    y, lse, flash_state = flash_fwd(
        xq, xk, xv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, dropout, use_causal_mask=True,
    )
    if rng_state is not None:
        # reset the original rng state
        assert org_rng_state is not None
        torch.cuda.set_rng_state(org_rng_state)

    return y, lse, flash_state


def flash_attention_fwd(
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    cu_seqlens_q: Optional[Tensor],
    cu_seqlens_k: Optional[Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    scale: float,
    dropout: float = 0.0,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    rng_state = None if dropout == 0 else torch.cuda.get_rng_state()
    y, lse, flash_rng_state = flash_fwd(
        xq, xk, xv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, scale, dropout, use_causal_mask=True,
    )
    return y, lse, flash_rng_state, rng_state


def flash_attention_bwd(
    y_grad: Tensor,
    y: Tensor,
    xq: Tensor,
    xk: Tensor,
    xv: Tensor,
    softmax_lse: Tensor,
    cu_seqlens_q: Optional[Tensor],
    cu_seqlens_k: Optional[Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    scale: float,
    dropout: float = 0.0,
    rng_state: Optional[Tensor] = None,
    deterministic: bool = True
) -> Tuple[Tensor, Tensor, Tensor]:
    return flash_bwd(
        y_grad, y, xq, xk, xv, softmax_lse, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        scale, dropout, rng_state, use_causal_mask=True, deterministic=deterministic
    )





def swiglu_forward(
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Optional[Tensor],
    dropout: float,
    swiglu: bool,
):
    # fc1 & fc3
    if swiglu:
        h1 = F.linear(x, w1)
        h3 = F.linear(x, w3)
        hidden = F.silu(h1)
        hidden = torch.mul(hidden, h3, out=hidden)
    else:
        h1 = F.linear(x, w1)
        h3 = None
        hidden = F.silu(h1)

    hidden, hidden_rng_state = memory_efficient_dropout_fwd(hidden, dropout, True)
    out = F.linear(hidden, w2)
    return h1, h3, out, hidden_rng_state


def swiglu_backward(
    y_grad: Tensor,
    xf: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Optional[Tensor],
    h1: Tensor,
    h3: Optional[Tensor],
    dropout: float,
    rng_state: Optional[Tensor],
    x: Tensor,
    x_mean: Optional[Tensor],
    x_invvar: Tensor,
    norm_w: Optional[Tensor],
    norm_b: Optional[Tensor],
    norm_groups: int,
    apply_rmsnorm: bool,
    gather_before_norm: bool,
):
    assert xf.shape == y_grad.shape, (xf.shape, y_grad.shape)

    # B x L x E
    h1s = F.silu(h1)
    h, h_noise = memory_efficient_dropout_fwd(h1s if h3 is None else h1s * h3, dropout, True, rng_state)
    # B x L x D, D x E -> B x L x E
    h_grad = y_grad.matmul(w2)
    h_grad = memory_efficient_dropout_bwd(h_grad, dropout, rng_state, h_noise)

    if h3 is not None:
        h1s_grad = h_grad * h3
        h3_grad = h_grad * h1s
    else:
        h1s_grad = h_grad
        h3_grad = None

    h1_grad = torch.ops.aten.silu_backward(h1s_grad, h1)
    xf_grad = h1_grad.matmul(w1)
    if h3_grad is not None:
        xf_grad = torch.add(xf_grad, h3_grad.matmul(w3), out=xf_grad)

    handle_norm_w = None
    handle_norm_b = None
    if gather_before_norm:
        x_grad, norm_w_grad, norm_b_grad = layer_or_rmsnorm_bwd(
            xf_grad, x, x_mean, x_invvar, norm_w, norm_b, norm_groups, apply_rmsnorm
        )
        x_grad, handle = reduce_scatter(x_grad, parallel_region='model', async_op=True)
        if norm_w_grad is not None:
            norm_w_grad, handle_norm_w = reduce_scatter(norm_w_grad, parallel_region='model', async_op=True)
        if norm_b_grad is not None:
            norm_b_grad, handle_norm_b = reduce_scatter(norm_b_grad, parallel_region='model', async_op=True)
    else:
        xf_grad, handle = reduce_scatter(xf_grad, parallel_region='model', async_op=True)

    # B*L x D
    xf_flat = xf.flatten(end_dim=-2)
    # B*L x E
    h = h.flatten(end_dim=-2)
    # E x B*L, B*L x D -> E x D
    w1_grad = h1_grad.flatten(end_dim=-2).t().matmul(xf_flat)
    w3_grad = None if h3_grad is None else h3_grad.flatten(end_dim=-2).t().matmul(xf_flat)
    w2_grad = y_grad.flatten(end_dim=-2).t().matmul(h)

    # wait for x_grad
    if handle is not None:
        handle.wait()
    if handle_norm_w is not None:
        handle_norm_w.wait()
    if handle_norm_b is not None:
        handle_norm_b.wait()

    if not gather_before_norm:
        x_grad, norm_w_grad, norm_b_grad = layer_or_rmsnorm_bwd(
            xf_grad, x, x_mean, x_invvar, norm_w, norm_b, norm_groups, apply_rmsnorm
        )

    return x_grad, w1_grad, w2_grad, w3_grad, norm_w_grad, norm_b_grad


def grouped_experts_fwd(
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
    group_sizes: List[int],
    backend: str,
    memory_efficient: bool,
    dropout: float,
    hidden_rng_state: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    h1 = multi_group_matmul_fwd(x, w1, group_sizes, True, backend)
    h3 = multi_group_matmul_fwd(x, w3, group_sizes, True, backend)
    h1s = F.silu(h1)
    if memory_efficient:
        hidden = torch.mul(h1s, h3, out=h1s)
        h1s = None
    else:
        hidden = h1s * h3
    hidden, hidden_rng_state_or_noise = memory_efficient_dropout_fwd(hidden, dropout, True, hidden_rng_state)
    out = multi_group_matmul_fwd(hidden, w2, group_sizes, True, backend)
    return out, h1, h1s, h3, hidden, hidden_rng_state_or_noise


def grouped_experts_bwd(
    y_grad: Tensor,
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    w3: Tensor,
    h1: Tensor,
    h1s: Tensor,
    h3: Tensor,
    hidden: Tensor,
    group_sizes: List[int],
    backend: str,
    memory_efficient: bool,
    dropout: float,
    hidden_rng_state: Optional[Tensor],
    hidden_noise: Optional[Tensor]
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    h_grad, w2_grad = multi_group_matmul_bwd(y_grad, w2, hidden, group_sizes, True, backend)
    h_grad = memory_efficient_dropout_bwd(h_grad, dropout, hidden_rng_state, hidden_noise)
    # x_grad from h1
    h1s_grad = torch.mul(h_grad, h3, out=h3) if memory_efficient else h_grad * h3
    h1_grad = torch.ops.aten.silu_backward(h1s_grad, h1)
    x_grad, w1_grad = multi_group_matmul_bwd(h1_grad, w1, x, group_sizes, True, backend)
    # x_grad from h3
    h3_grad = torch.mul(h_grad, h1s, out=h_grad)
    x_grad_h3, w3_grad = multi_group_matmul_bwd(h3_grad, w3, x, group_sizes, True, backend)

    x_grad = torch.add(x_grad, x_grad_h3, out=x_grad)
    return x_grad, w1_grad, w2_grad, w3_grad


def apply_rope(x: Tensor, freqs_cis: Tensor, head_dim: int, rope_head_dim: int, backward: bool):
    if rope_head_dim == head_dim:
        x = apply_rotary_embedding(x, freqs_cis=freqs_cis, backward=backward)
    elif rope_head_dim > 0:
        x_rope = apply_rotary_embedding(x[:, :, :, :rope_head_dim], freqs_cis=freqs_cis, backward=backward)
        x[:, :, :, :rope_head_dim] = x_rope
    return x


def apply_ropes(xq: Tensor, xk: Tensor, freqs_cis: Tensor, head_dim: int, rope_head_dim: int, backward: bool):
    if rope_head_dim == head_dim:
        xq, xk = apply_rotary_embeddings(xq, xk, freqs_cis=freqs_cis, backward=backward)
    elif rope_head_dim > 0:
        xq_rope, xk_rope = apply_rotary_embeddings(xq[:, :, :, :rope_head_dim], xk[:, :, :, :rope_head_dim], freqs_cis=freqs_cis, backward=backward)
        xq[:, :, :, :rope_head_dim] = xq_rope
        xk[:, :, :, :rope_head_dim] = xk_rope
    return xq, xk
