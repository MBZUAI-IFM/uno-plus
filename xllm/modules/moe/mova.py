from typing import Optional, Tuple, Any
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from xllm.utils import get_init_fn
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.distributed import (
    get_model_parallel_world_size,
)
from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    GroupRowParallelLinear,
    scatter_to_model_parallel_region,
    gather_copy_model_parallel_region
)
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.modules.multihead_attention import _InnerAttention
from xllm.modules.fused_ops import memory_efficient_dropout
from .router import TopKRouter
from .permute import expand_rows, inverse_permutation, permute_rows
from xllm.launch_opts import FAST_PERMUTE


class MOVAttention(nn.Module):
    """
    Mixture-of-value attention layer.
    """
    def __init__(
        self,
        mdim: int,
        n_heads: int,
        n_kv_heads: Optional[int],
        head_dim: Optional[int],
        rope_head_dim: Optional[int],
        num_values: int,
        num_activated_values: int,
        qknorm: bool,
        norm_eps: float,
        apply_attn_gate: bool,
        attn_gate_func: Optional[str],
        attention_dropout: float,
        hidden_dropout: float,
        efficient_attn: Optional[str],
        value_backend: str = 'sequential',
        router_score_func: str = 'sigmoid',
        router_bias: bool = False,
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        init_mode: str = 'he',
        init_std: Optional[float] = None,
    ):
        super().__init__()
        self.mdim = mdim
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = mdim // n_heads if head_dim is None else head_dim
        self.rope_head_dim = self.head_dim if rope_head_dim is None else rope_head_dim
        assert self.n_heads % self.n_kv_heads == 0
        assert 0 <= self.rope_head_dim <= self.head_dim

        self.n_values = num_values
        self.topk = num_activated_values
        self.qknorm = qknorm

        # Divide the weight matrix along the last dimension.
        model_parallel_world_size = get_model_parallel_world_size()
        self.local_heads = divide_and_check_no_remainder(self.n_heads, model_parallel_world_size)
        self.local_kv_heads = divide_and_check_no_remainder(self.n_kv_heads, model_parallel_world_size)

        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        self.efficient_attn = efficient_attn
        self.value_backend = value_backend
        self.apply_attn_gate = apply_attn_gate
        self.attn_gate_fn = attn_gate_func
        self.init_mode = init_mode
        self.init_std = init_std

        init_fn = get_init_fn(init_mode, dim=mdim, std=init_std)
        # router
        self.router = TopKRouter(
            mdim,
            self.n_values,
            self.topk,
            bias=router_bias,
            bias_update_rate=router_bias_update_rate,
            score_func=router_score_func,
            scaling_factor=router_scaling_factor,
            init_method=init_fn
        )

        self.wq = ColumnParallelLinear(
            mdim,
            self.n_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        self.wk = ColumnParallelLinear(
            mdim,
            self.n_kv_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        self.wv = GroupRowParallelLinear(
            mdim,
            self.n_kv_heads * self.head_dim,
            self.n_values,
            backend=self.value_backend,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn
        )

        self.wr = ColumnParallelLinear(
            mdim,
            self.n_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        ) if self.apply_attn_gate else None

        self.query_norm = GroupRMSNorm(
            self.n_heads * self.head_dim,
            num_groups=self.n_heads,
            elementwise_affine=True,
            eps=norm_eps,
            memory_efficient=True,  # for qknorm, always use efficient memory
        ) if self.qknorm else None

        self.key_norm = GroupRMSNorm(
            self.n_kv_heads * self.head_dim,
            num_groups=self.n_kv_heads,
            elementwise_affine=True,
            eps=norm_eps,
            memory_efficient=True,  # for qknorm, always use efficient memory
        ) if self.qknorm else None

        self.inner_attention = _InnerAttention(
            self.local_heads,
            self.local_kv_heads,
            self.head_dim,
            self.rope_head_dim,
            self.attention_dropout,
            self.efficient_attn,
        )

        self.wo = RowParallelLinear(
            self.n_heads * self.head_dim,
            mdim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn,
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor]] = None,
        load_balancing_type: Optional[str] = None,
        block_mask: Optional[Any] = None,
        lora_mask: Optional[Tensor] = None,
        discard_kv_length: int = 0,
    ):
        bsz, slen, _ = x.shape
        if lora_mask is not None and lora_mask.shape != (bsz, slen):
            raise ValueError("MoVA LoRA mask must match token positions")
        sx = scatter_to_model_parallel_region(x) if x.shape[-1] > self.router.input_size_per_partition else x
        # B x L x K
        routing_scores, routing_indices, tokens_per_expert, aux_loss = self.router(sx, load_balancing_type)
        # B*L*K
        sorted_indices = torch.argsort(routing_indices.flatten(), stable=True)
        inverse_indices = inverse_permutation(sorted_indices) if FAST_PERMUTE else None
        permute_indices = sorted_indices // self.topk
        # B*L*K x D/TP
        if FAST_PERMUTE:
            permuted_sx = expand_rows(sx.view(bsz * slen, -1), sorted_indices, inverse_indices, self.topk)
        else:
            permuted_sx = torch.index_select(sx.view(bsz * slen, -1), 0, permute_indices)
        # B*L*K x V/TP
        routed_lora_mask = None
        active_group_sizes = None
        if lora_mask is not None:
            target_mask = lora_mask.to(torch.bool)
            routed_lora_mask = torch.index_select(
                target_mask.reshape(-1), 0, permute_indices
            )
            if getattr(self.wv, "sparse_mask_compute", False):
                active_tokens_per_expert = torch.bincount(
                    routing_indices[target_mask].reshape(-1), minlength=self.n_values
                )
                combined_sizes = torch.cat((tokens_per_expert, active_tokens_per_expert)).tolist()
                group_sizes = combined_sizes[:self.n_values]
                active_group_sizes = combined_sizes[self.n_values:]
        if active_group_sizes is None:
            group_sizes = tokens_per_expert.tolist()
        if type(self.wv).__name__ in (
            "ShardedLoRAGroupRowParallelLinear",
            "SharedLoRAGroupRowParallelLinear",
        ):
            xv = F.silu(self.wv(
                permuted_sx, group_sizes,
                routed_lora_mask=routed_lora_mask,
                active_group_sizes=active_group_sizes,
            ))
        else:
            xv = F.silu(self.wv(permuted_sx, group_sizes))
        # re-order
        if FAST_PERMUTE:
            xv = permute_rows(xv, inverse_indices, sorted_indices)
        else:
            inverse_indices = torch.argsort(sorted_indices, stable=True)
            # B*L*K x V/TP
            xv = torch.index_select(xv, 0, inverse_indices)
        # B x L x V/TP
        xv = (xv.view(bsz, slen, self.topk, -1) * routing_scores.unsqueeze(3)).sum(dim=2)

        # gather when grouped norm layer
        mx = gather_copy_model_parallel_region(x) if x.shape[-1] < self.mdim else x
        xq = self.wq(mx)
        xk = self.wk(mx)
        if self.qknorm:
            xq = self.query_norm(xq)
            xk = self.key_norm(xk)

        attn, new_cache = self.inner_attention(
            xq, xk, xv, freqs_cis, attn_mask, segments, deterministic, cache,
            discard_kv_length=discard_kv_length, block_mask=block_mask,
        )
        if self.apply_attn_gate:
            if self.attn_gate_fn == "silu":
                r = F.silu(self.wr(mx))
            elif self.attn_gate_fn == "softplus":
                r = F.softplus(self.wr(mx), beta=math.log(2))
            else:
                raise ValueError(f"Unknown attention gate function {self.attn_gate_fn}")
            attn = attn * r

        attn = memory_efficient_dropout(attn, self.hidden_dropout, self.training)
        out = self.wo(attn)

        return out, aux_loss, new_cache

    def extra_repr(self) -> str:
        return 'dim={}, heads={} ({}), head_dim={} ({}), values={} ({}), backend=({}, {}), gate={}, init={} ({})'.format(
            self.mdim, self.n_heads, self.n_kv_heads, self.head_dim, self.rope_head_dim,
            self.n_values, self.topk, self.efficient_attn, self.value_backend,
            self.attn_gate_fn if self.apply_attn_gate else None, self.init_mode, self.init_std
        )
