from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    scatter_to_model_parallel_region,
)
from xllm.modules.moe import all_to_all_expert_parallel_region
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.utils import get_init_fn
from .router import TopKRouter
from .expert import Expert
from .permute import expand_rows, inverse_permutation, permute_rows
from xllm.launch_opts import FAST_PERMUTE, GROUPED_MM


class NormalizedMoE(nn.Module):
    def __init__(
        self,
        model_dim: int,
        expert_inter_dim: int,
        num_experts: int,
        num_activated_experts: int,
        num_shared_experts: int,
        expert_backend: str = 'sequential',
        router_score_func: str = 'sigmoid',
        router_bias: bool = False,
        router_bias_update_rate: Optional[float] = None,
        router_scaling_factor: Optional[float] = None,
        dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        norm_num_groups: int = 1,
        norm_affine: bool = True,
        norm_eps: float = 1e-6,
        memory_efficient_norm: bool = False,
        apply_rmsnorm: bool = False,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None
    ):
        super().__init__()

        self.model_dim = model_dim
        self.inter_dim = expert_inter_dim
        self.n_experts = num_experts
        self.topk = num_activated_experts
        self.n_shared_experts = num_shared_experts
        self.dropout = dropout
        self.hidden_dropout = hidden_dropout
        self.init_mode = init_mode
        self.init_std = init_std

        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        self.n_local_experts = divide_and_check_no_remainder(num_experts, world_size)
        self.expert_start_idx = rank * self.n_local_experts
        self.expert_end_idx = (rank + 1) * self.n_local_experts

        norm_cls = GroupRMSNorm if apply_rmsnorm else GroupLayerNorm
        self.norm = norm_cls(
            model_dim,
            num_groups=norm_num_groups,
            elementwise_affine=norm_affine,
            eps=norm_eps,
            memory_efficient=memory_efficient_norm,
            disable_input_reduce=True
        )
        init_fn = get_init_fn(init_mode, dim=model_dim, std=init_std)
        # router
        self.router = TopKRouter(
            model_dim,
            self.n_experts,
            self.topk,
            bias=router_bias,
            bias_update_rate=router_bias_update_rate,
            score_func=router_score_func,
            scaling_factor=router_scaling_factor,
            init_method=init_fn
        )
        # routed experts
        self.experts = Expert(
            model_dim,
            expert_inter_dim,
            num_experts,
            backend=expert_backend,
            hidden_dropout=hidden_dropout,
            init_mode=init_mode,
            init_std=init_std
        )

        # shared experts
        ffn_hidden_dim = self.inter_dim * self.n_shared_experts
        self.fc1 = RowParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=False,
            init_method=init_fn
        ) if ffn_hidden_dim > 0 else None

        self.fc2 = ColumnParallelLinear(
            ffn_hidden_dim,
            model_dim,
            bias=False,
            input_is_parallel=False,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=ffn_hidden_dim, std=init_std),
        ) if ffn_hidden_dim > 0 else None

        self.fc3 = RowParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=False,
            init_method=init_fn
        ) if ffn_hidden_dim > 0 else None

    def forward(self, x, residual, load_balancing_type: Optional[str] = None):
        bsz, slen, _ = x.shape
        # B x L x D/TP
        x = self.norm(x)
        if self.norm.gather_input:
            x = scatter_to_model_parallel_region(x)

        # shared experts
        if self.fc1 is not None:
            # B x L x H*s
            hidden = F.silu(self.fc1(x)) * self.fc3(x)
            # B x L x D/TP
            y1 = self.fc2(memory_efficient_dropout(hidden, self.hidden_dropout, self.training))
        else:
            y1 = None

        rank = get_model_parallel_rank()
        world_size = get_model_parallel_world_size()
        # B x L x K
        routing_scores, routing_indices, tokens_per_expert, aux_loss = self.router(x, load_balancing_type)
        # B*L x D/TP
        x = x.view(bsz * slen, -1)
        # B*L*K
        routing_indices = routing_indices.flatten()
        # B*L*K
        sorted_indices = torch.argsort(routing_indices, stable=True)
        inverse_indices = inverse_permutation(sorted_indices) if FAST_PERMUTE else None
        permute_indices = sorted_indices // self.topk
        # N
        if GROUPED_MM:
            # one D2H sync for the all-to-all splits; the grouped GEMM offsets stay on device
            group_sizes = torch.cumsum(
                tokens_per_expert[self.expert_start_idx:self.expert_end_idx], 0, dtype=torch.int32)
        else:
            group_sizes = tokens_per_expert[self.expert_start_idx:self.expert_end_idx].tolist()
        input_splits = tokens_per_expert.view(-1, self.n_local_experts).sum(dim=1).tolist()
        curr_bsz = input_splits[rank]
        output_splits = [curr_bsz for _ in range(world_size)]

        # routed experts
        # Shared-expert LoRA on the routed experts needs each slot's LoRA mask
        # on the rank that runs its expert. Every TP rank holds the same
        # tokens, so each appends the same mask column to its feature shard;
        # after the all-to-all the column is read from rank 0's chunk and
        # stripped before the experts run.
        slot_lora_mask = self._routed_slot_lora_mask(x, permute_indices, bsz, slen)
        # B*L*K x D/TP
        if FAST_PERMUTE:
            permuted_x = expand_rows(x, sorted_indices, inverse_indices, self.topk)
        else:
            permuted_x = torch.index_select(x, 0, permute_indices)
        if slot_lora_mask is not None:
            # B*L*K x (D/TP + 1)
            permuted_x = torch.cat((permuted_x, slot_lora_mask.unsqueeze(1)), dim=1)
        x = all_to_all_expert_parallel_region(permuted_x, input_splits, output_splits)
        # B' x D
        if curr_bsz > 0:
            if slot_lora_mask is None:
                x = x.view(world_size, curr_bsz, -1).transpose(0, 1).reshape(curr_bsz, -1)
                y2 = self.experts(x, group_sizes)
            else:
                x = x.view(world_size, curr_bsz, -1)
                expert_lora_mask = x[0, :, -1]
                # contiguous(): stripping the mask column leaves a row stride of
                # D/TP + 1, which kernels that assume dense rows (TE grouped GEMM)
                # would misread.
                x = x[:, :, :-1].transpose(0, 1).reshape(curr_bsz, -1).contiguous()
                y2 = self.experts(x, group_sizes, slot_lora_mask=expert_lora_mask)
            y2 = y2.view(curr_bsz, world_size, -1).transpose(0, 1).reshape(world_size * curr_bsz, -1)
        else:
            y2 = x if slot_lora_mask is None else x[:, :-1]
        y2 = all_to_all_expert_parallel_region(y2, output_splits, input_splits)
        # re-order
        if FAST_PERMUTE:
            y2 = permute_rows(y2, inverse_indices, sorted_indices)
        else:
            inverse_indices = torch.argsort(sorted_indices, stable=True)
            # B*L*K x D/TP
            y2 = torch.index_select(y2, 0, inverse_indices)
        # B x L x D/TP
        y2 = (y2.view(bsz, slen, self.topk, -1) * routing_scores.unsqueeze(3)).sum(dim=2)
        # combine shared expert
        y = y1 + y2 if y1 is not None else y2

        # residual
        out = memory_efficient_dropout(y, self.dropout, self.training) + residual
        return out, aux_loss

    def _routed_slot_lora_mask(
        self,
        x: torch.Tensor,
        permute_indices: torch.Tensor,
        bsz: int,
        slen: int,
    ) -> Optional[torch.Tensor]:
        """Per-slot LoRA mask for a shared-expert LoRA wrapper, else None.

        The wrapper (``SharedLoRAExpert``) is a LoRALayer, so lora_runtime
        sets the token mask on it. Without a wrapper, with LoRA disabled, or
        with no mask (LoRA on every token) the routed path is unchanged.
        """
        experts = self.experts
        if not getattr(experts, "routes_slot_lora_mask", False):
            return None
        if experts.lora_disabled or experts.lora_mask is None:
            return None
        token_mask = experts.lora_mask
        if tuple(token_mask.shape) != (bsz, slen):
            raise ValueError(
                f"MoE LoRA mask shape {tuple(token_mask.shape)} does not match "
                f"token positions {(bsz, slen)}"
            )
        token_mask = token_mask.reshape(-1).to(device=x.device, dtype=x.dtype)
        return torch.index_select(token_mask, 0, permute_indices)

    def extra_repr(self) -> str:
        return 'mdim={}, edim={}, experts={} ({}, {}), init={} ({})'.format(
            self.model_dim, self.inter_dim, self.n_experts, self.topk,
            self.n_shared_experts, self.init_mode, self.init_std
        )
