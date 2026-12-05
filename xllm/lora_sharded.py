"""Experimental tensor-parallel LoRA with both A and B sharded.

This module intentionally lives beside the existing LoRA implementation so the
production training entrypoint keeps its current parameter layout.  The
experimental layout computes

    x -> A (column sharded) -> local dropout -> B (row sharded)

and returns an output with the same TP layout as the wrapped xLLM parallel
linear layer.
"""

import math
import os
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from xllm.distributed import (
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.lora import (
    LoRALayer,
    _broadcast_model_parallel_parameter,
    _model_parallel_state,
    disable_lora,
    lora_enabled,
    lora_parameter_summary,
    mark_only_lora_as_trainable,
)
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.fused_ops import mgmm
from xllm.parameter_layout import mark_tensor_parallel_replicated
from xllm.launch_opts import FAST_PERMUTE
from xllm.modules.moe.permute import select_unique_rows


def _select_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # MOVA_FAST_PERMUTE=1: distinct rows, so the backward is an index_copy, not bf16 atomics
    return select_unique_rows(x, idx) if FAST_PERMUTE else torch.index_select(x, 0, idx)
from xllm.modules.model_parallel import (
    copy_to_model_parallel_region,
    gather_copy_model_parallel_region,
    reduce_from_model_parallel_region,
    reduce_scatter_model_parallel_region,
    scatter_to_model_parallel_region,
)


def _parse_target_modules(target_modules: str) -> List[str]:
    return [target.strip() for target in target_modules.split(",") if target.strip()]


def _matches_target(name: str, target_modules: Iterable[str]) -> bool:
    leaf_name = name.rsplit(".", 1)[-1]
    for target in target_modules:
        if target == "all_linear":
            return True
        if leaf_name == target or name.endswith(target):
            return True
    return False


def _get_parent_module(root: nn.Module, module_name: str) -> Tuple[nn.Module, str]:
    if "." not in module_name:
        return root, module_name
    parent_name, child_name = module_name.rsplit(".", 1)
    return root.get_submodule(parent_name), child_name


class _ShardedLoRAParallelLinear(LoRALayer):
    """Common A-column/B-row LoRA implementation for xLLM TP linears."""

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        self._output_is_parallel()  # validate and cache before any FSDP wrap
        tp_size = get_model_parallel_world_size()
        local_rank = divide_and_check_no_remainder(rank, tp_size)
        weight = base_layer.weight

        # A is column-parallel over its output/rank dimension. B is
        # row-parallel over the corresponding input/rank dimension.
        self.lora_a = nn.Parameter(
            torch.empty(
                local_rank,
                base_layer.in_features,
                device=weight.device,
                dtype=weight.dtype,
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                local_rank,
                device=weight.device,
                dtype=weight.dtype,
            )
        )
        # Build one logical A on CPU on every rank and select the local rows.
        # This mirrors xLLM's TP affine initialization while also supporting
        # tests that wrap a linear layer after it has moved to CUDA.
        master_lora_a = torch.empty(
            rank,
            base_layer.in_features,
            dtype=weight.dtype,
            device="cpu",
        )
        nn.init.kaiming_uniform_(master_lora_a, a=math.sqrt(5))
        tp_rank = get_model_parallel_rank()
        with torch.no_grad():
            self.lora_a.copy_(
                master_lora_a[
                    tp_rank * local_rank:(tp_rank + 1) * local_rank
                ].to(device=weight.device)
            )

    def _input_for_lora_a(self, input_: torch.Tensor) -> torch.Tensor:
        if self.base_layer.input_is_parallel:
            # A needs the complete input on every TP rank. Its backward must
            # sum contributions from every A shard and return an input shard.
            return gather_copy_model_parallel_region(input_)

        # The input is replicated. Match the wrapped ColumnParallelLinear
        # contract when it requests input-gradient reduction. The native xLLM
        # attention/FFN ColumnParallelLinear layers disable this reduction
        # because their caller already owns the replicated-to-sharded mapping.
        disable_input_reduce = bool(
            getattr(self.base_layer, "disable_input_reduce", False)
        )
        if disable_input_reduce:
            return input_
        return copy_to_model_parallel_region(input_)

    def _output_is_parallel(self) -> bool:
        # Resolve from the unwrapped base type once: base_layer may later be
        # replaced by a nested FSDP wrapper (lora_fsdp_nest_frozen).
        cached = self.__dict__.get("_lora_output_is_parallel")
        if cached is not None:
            return cached
        base = self.base_layer
        base = getattr(base, "_fsdp_wrapped_module", base)
        if type(base).__name__ == "ColumnParallelLinear":
            result = not base.gather_output
        elif type(base).__name__ == "RowParallelLinear":
            result = bool(base.parallel_output)
        else:
            raise TypeError(
                f"Unsupported sharded LoRA base layer: {type(base).__name__}"
            )
        self.__dict__["_lora_output_is_parallel"] = result
        return result

    def _lora_forward(self, input_: torch.Tensor) -> torch.Tensor:
        input_full = self._input_for_lora_a(input_)
        rank_parallel = F.linear(input_full, self.lora_a)
        rank_parallel = memory_efficient_dropout(
            rank_parallel,
            self.lora_dropout_p,
            self.training,
        )
        output_partial = F.linear(rank_parallel, self.lora_b) * self.scaling
        if self._output_is_parallel():
            return reduce_scatter_model_parallel_region(output_partial)
        return reduce_from_model_parallel_region(output_partial)

    def _sparse_masked_lora_forward(self, input_: torch.Tensor) -> torch.Tensor:
        mask = self.lora_mask
        if mask is None:
            return self._lora_forward(input_)
        if tuple(mask.shape) != tuple(input_.shape[:-1]):
            raise ValueError(
                f"LoRA mask shape {tuple(mask.shape)} does not match input "
                f"prefix {tuple(input_.shape[:-1])}"
            )
        active_indices = self.lora_active_indices
        if active_indices is None:
            active_indices = torch.nonzero(
                mask.reshape(-1), as_tuple=False
            ).flatten()
        if active_indices.numel() == 0:
            return self._apply_lora_mask(self._lora_forward(input_))
        flat_input = input_.reshape(-1, input_.shape[-1])
        active_output = self._lora_forward(
            _select_rows(flat_input, active_indices)
        )
        flat_output = active_output.new_zeros(
            (flat_input.shape[0], active_output.shape[-1])
        )
        flat_output = torch.index_copy(
            flat_output, 0, active_indices, active_output
        )
        return flat_output.reshape(*input_.shape[:-1], active_output.shape[-1])

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        output = self.base_layer(input_)
        if self.lora_disabled:
            return output
        if getattr(self, "sparse_mask_compute", False) and self.lora_mask is not None:
            return output + self._sparse_masked_lora_forward(input_)
        lora_output = self._apply_lora_mask(self._lora_forward(input_))
        return output + lora_output


class ShardedLoRAColumnParallelLinear(_ShardedLoRAParallelLinear):
    pass


class ShardedLoRARowParallelLinear(_ShardedLoRAParallelLinear):
    pass


class ShardedLoRAGroupRowParallelLinear(LoRALayer):
    """LoRA for MoVA's routed ``GroupRowParallelLinear`` value experts.

    A is sharded over the input dimension exactly like the base grouped row
    projection. Its rank activations are reduced across TP, then a replicated B
    projects to the full value width and the result is scattered to the same
    output layout as the base layer.
    """

    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        if not base_layer.input_is_parallel or not base_layer.parallel_output:
            raise ValueError(
                "MoVA grouped LoRA currently requires input_is_parallel=true "
                "and parallel_output=true"
            )
        if dropout != 0.0:
            raise ValueError("MoVA grouped value LoRA currently requires lora_dropout=0")

        backend_override = os.environ.get(
            "MOVA_LORA_GROUPED_BACKEND", ""
        ).strip().lower()
        if backend_override and backend_override not in {
            "sequential", "nested", "torch", "te", "padded"
        }:
            raise ValueError(
                "MOVA_LORA_GROUPED_BACKEND must be one of sequential, nested, "
                "torch, te, or padded"
            )
        # Unset: a TE base layer gets torch._grouped_mm (one kernel per
        # projection) instead of TE's per-group cuBLAS loop, which issues one
        # GEMM per value expert and made per_expert decoding 7-22% slower.
        # Other base backends (sequential/nested CPU references, torch) are
        # inherited. The env var still forces any backend, e.g. "te".
        self.lora_backend = backend_override or (
            "torch" if base_layer.backend == "te" else base_layer.backend
        )
        self.padded_group_chunk = int(
            os.environ.get("MOVA_LORA_PADDED_GROUP_CHUNK", "64")
        )
        if self.padded_group_chunk <= 0:
            raise ValueError("MOVA_LORA_PADDED_GROUP_CHUNK must be positive")
        sort_groups = os.environ.get(
            "MOVA_LORA_PADDED_SORT_GROUPS", "0"
        ).strip()
        if sort_groups not in {"0", "1"}:
            raise ValueError("MOVA_LORA_PADDED_SORT_GROUPS must be 0 or 1")
        self.padded_sort_groups = sort_groups == "1"

        tp_size = get_model_parallel_world_size()
        tp_rank = get_model_parallel_rank()
        weight = base_layer.weight
        master_a = torch.empty(
            base_layer.num_groups,
            rank,
            base_layer.in_features,
            device="cpu",
            dtype=weight.dtype,
        )
        nn.init.kaiming_uniform_(master_a, a=math.sqrt(5))
        local_input = divide_and_check_no_remainder(base_layer.in_features, tp_size)
        self.lora_a = nn.Parameter(
            master_a[
                :,
                :,
                tp_rank * local_input:(tp_rank + 1) * local_input,
            ].to(device=weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                base_layer.num_groups,
                base_layer.out_features,
                rank,
                device=weight.device,
                dtype=weight.dtype,
            )
        )
        # B is replicated on every TP rank with identical gradients; count it
        # once in the TP-aware grad-norm clip.
        mark_tensor_parallel_replicated(self.lora_b)

    def _padded_lora_forward(
        self,
        lora_input: torch.Tensor,
        group_sizes: List[int],
    ) -> torch.Tensor:
        num_tokens = lora_input.shape[0]
        if len(group_sizes) != self.base_layer.num_groups:
            raise ValueError(
                "Grouped LoRA group count does not match the Value experts"
            )
        if sum(group_sizes) != num_tokens:
            raise ValueError("Grouped LoRA group sizes do not cover the input tokens")

        if self.padded_group_chunk < len(group_sizes):
            rank_partial = self._chunked_padded_grouped_linear(
                lora_input,
                self.lora_a,
                group_sizes,
            )
            rank_full = reduce_from_model_parallel_region(rank_partial)
            return self._chunked_padded_grouped_linear(
                rank_full,
                self.lora_b,
                group_sizes,
            )

        max_group_size = max(group_sizes)
        sizes = torch.tensor(
            group_sizes, device=lora_input.device, dtype=torch.long
        )
        group_ids = torch.repeat_interleave(
            torch.arange(len(group_sizes), device=lora_input.device),
            sizes,
            output_size=num_tokens,
        )
        group_starts = torch.cumsum(sizes, dim=0) - sizes
        positions = (
            torch.arange(num_tokens, device=lora_input.device)
            - torch.repeat_interleave(
                group_starts,
                sizes,
                output_size=num_tokens,
            )
        )
        padded_input = lora_input.new_zeros(
            (len(group_sizes), max_group_size, lora_input.shape[-1])
        )
        padded_input = padded_input.index_put((group_ids, positions), lora_input)
        rank_partial = torch.bmm(padded_input, self.lora_a.transpose(1, 2))
        rank_full = reduce_from_model_parallel_region(rank_partial)
        padded_output = torch.bmm(rank_full, self.lora_b.transpose(1, 2))
        return padded_output[group_ids, positions]

    def _chunked_padded_grouped_linear(
        self,
        flat_input: torch.Tensor,
        weights: torch.Tensor,
        group_sizes: List[int],
    ) -> torch.Tensor:
        if not self.padded_sort_groups:
            output_parts = []
            token_start = 0
            for group_start in range(
                0, len(group_sizes), self.padded_group_chunk
            ):
                group_end = min(
                    group_start + self.padded_group_chunk,
                    len(group_sizes),
                )
                chunk_sizes = group_sizes[group_start:group_end]
                chunk_tokens = sum(chunk_sizes)
                chunk_input = flat_input[token_start:token_start + chunk_tokens]
                token_start += chunk_tokens
                if chunk_tokens == 0:
                    continue

                sizes = torch.tensor(
                    chunk_sizes,
                    device=flat_input.device,
                    dtype=torch.long,
                )
                group_ids = torch.repeat_interleave(
                    torch.arange(len(chunk_sizes), device=flat_input.device),
                    sizes,
                    output_size=chunk_tokens,
                )
                group_starts = torch.cumsum(sizes, dim=0) - sizes
                positions = (
                    torch.arange(chunk_tokens, device=flat_input.device)
                    - torch.repeat_interleave(
                        group_starts,
                        sizes,
                        output_size=chunk_tokens,
                    )
                )
                padded_input = flat_input.new_zeros(
                    (
                        len(chunk_sizes),
                        max(chunk_sizes),
                        flat_input.shape[-1],
                    )
                )
                padded_input = padded_input.index_put(
                    (group_ids, positions), chunk_input
                )
                padded_output = torch.bmm(
                    padded_input,
                    weights[group_start:group_end].transpose(1, 2),
                )
                output_parts.append(padded_output[group_ids, positions])

            if token_start != flat_input.shape[0]:
                raise RuntimeError(
                    "Chunked grouped LoRA did not consume all input tokens"
                )
            return torch.cat(output_parts, dim=0)

        token_starts = []
        token_start = 0
        for size in group_sizes:
            token_starts.append(token_start)
            token_start += size
        if token_start != flat_input.shape[0]:
            raise RuntimeError("Chunked grouped LoRA input size mismatch")

        group_order = sorted(
            range(len(group_sizes)), key=group_sizes.__getitem__
        )
        output_by_group = [None] * len(group_sizes)

        for order_start in range(0, len(group_order), self.padded_group_chunk):
            chunk_groups = group_order[
                order_start:order_start + self.padded_group_chunk
            ]
            chunk_sizes = [group_sizes[group] for group in chunk_groups]
            chunk_tokens = sum(chunk_sizes)
            if chunk_tokens == 0:
                for group in chunk_groups:
                    output_by_group[group] = flat_input.new_empty(
                        (0, weights.shape[1])
                    )
                continue

            chunk_input = torch.cat(
                [
                    flat_input[
                        token_starts[group]:token_starts[group] + group_sizes[group]
                    ]
                    for group in chunk_groups
                ],
                dim=0,
            )

            sizes = torch.tensor(
                chunk_sizes,
                device=flat_input.device,
                dtype=torch.long,
            )
            group_ids = torch.repeat_interleave(
                torch.arange(len(chunk_sizes), device=flat_input.device),
                sizes,
                output_size=chunk_tokens,
            )
            chunk_group_starts = torch.cumsum(sizes, dim=0) - sizes
            positions = (
                torch.arange(chunk_tokens, device=flat_input.device)
                - torch.repeat_interleave(
                    chunk_group_starts,
                    sizes,
                    output_size=chunk_tokens,
                )
            )
            padded_input = flat_input.new_zeros(
                (len(chunk_sizes), max(chunk_sizes), flat_input.shape[-1])
            )
            padded_input = padded_input.index_put(
                (group_ids, positions), chunk_input
            )
            padded_output = torch.bmm(
                padded_input,
                weights[chunk_groups].transpose(1, 2),
            )
            chunk_output = padded_output[group_ids, positions]
            output_start = 0
            for group, size in zip(chunk_groups, chunk_sizes):
                output_by_group[group] = chunk_output[
                    output_start:output_start + size
                ]
                output_start += size

        return torch.cat(output_by_group, dim=0)

    def forward(
        self,
        input_: torch.Tensor,
        group_sizes: List[int],
        routed_lora_mask: Optional[torch.Tensor] = None,
        active_group_sizes: Optional[List[int]] = None,
    ) -> torch.Tensor:
        output = self.base_layer(input_, group_sizes)
        if self.lora_disabled:
            return output

        use_sparse_mask = (
            getattr(self, "sparse_mask_compute", False)
            and routed_lora_mask is not None
        )
        if use_sparse_mask:
            if active_group_sizes is None:
                raise ValueError("Sparse grouped LoRA requires active_group_sizes")
            active_indices = torch.nonzero(
                routed_lora_mask.reshape(-1), as_tuple=False
            ).flatten()
            if active_indices.numel() == 0:
                use_sparse_mask = False
                active_indices = None
                lora_input = input_
                lora_group_sizes = group_sizes
            else:
                lora_input = _select_rows(input_, active_indices)
                lora_group_sizes = active_group_sizes
        else:
            active_indices = None
            lora_input = input_
            lora_group_sizes = group_sizes

        if self.lora_backend == "padded":
            lora_full = self._padded_lora_forward(lora_input, lora_group_sizes)
        else:
            rank_partial = mgmm(
                lora_input,
                self.lora_a,
                lora_group_sizes,
                True,
                self.lora_backend,
            )
            rank_full = reduce_from_model_parallel_region(rank_partial)
            lora_full = mgmm(
                rank_full,
                self.lora_b,
                lora_group_sizes,
                True,
                self.lora_backend,
            )
        active_lora_output = scatter_to_model_parallel_region(lora_full) * self.scaling
        if use_sparse_mask:
            lora_output = active_lora_output.new_zeros(
                (input_.shape[0], active_lora_output.shape[-1])
            )
            lora_output = torch.index_copy(
                lora_output, 0, active_indices, active_lora_output
            )
        elif routed_lora_mask is not None:
            lora_output = active_lora_output
            mask = routed_lora_mask.to(device=lora_output.device, dtype=lora_output.dtype)
            lora_output = lora_output * mask.reshape(-1, 1)
        elif self.lora_mask is not None:
            raise RuntimeError(
                "MoVA grouped value LoRA requires the router-permuted mask; "
                "MOVAttention must pass routed_lora_mask"
            )
        else:
            lora_output = active_lora_output
        return output + lora_output


class SharedLoRAGroupRowParallelLinear(LoRALayer):
    """One LoRA adapter shared by all of MoVA's routed value experts.

    Same TP layout as :class:`ShardedLoRAGroupRowParallelLinear` but without
    the expert dimension: ``lora_a`` [r, in/TP] is sharded over the input like
    the base grouped row projection, its rank activations are reduced across
    TP, and a TP-replicated ``lora_b`` [out, r] projects to the full value
    width before the result is scattered to the base layer's output layout.
    The adapter is applied to every routed slot (one row of the permuted
    input per selected expert), so a token routed to k experts computes the
    same delta k times; the routing weights then combine those copies exactly
    as they combine the per-expert outputs.

    ``lora_b`` gets identical gradients on every TP rank because every TP
    rank sees all tokens, as for the per-expert ``lora_b``.
    """

    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        if not base_layer.input_is_parallel or not base_layer.parallel_output:
            raise ValueError(
                "MoVA shared value LoRA requires input_is_parallel=true "
                "and parallel_output=true"
            )
        if dropout != 0.0:
            raise ValueError("MoVA shared value LoRA requires lora_dropout=0")

        tp_size = get_model_parallel_world_size()
        tp_rank = get_model_parallel_rank()
        weight = base_layer.weight
        # Draw A with a leading group dimension of 1 so its init scale
        # (kaiming fan-in over rank x in) matches one expert of the grouped
        # per-expert adapter; only the adapter layout differs between modes.
        master_a = torch.empty(
            1,
            rank,
            base_layer.in_features,
            device="cpu",
            dtype=weight.dtype,
        )
        nn.init.kaiming_uniform_(master_a, a=math.sqrt(5))
        local_input = divide_and_check_no_remainder(base_layer.in_features, tp_size)
        self.lora_a = nn.Parameter(
            master_a[
                0,
                :,
                tp_rank * local_input:(tp_rank + 1) * local_input,
            ].contiguous().to(device=weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                base_layer.out_features,
                rank,
                device=weight.device,
                dtype=weight.dtype,
            )
        )
        # Replicated on every TP rank (see class docstring); count it once in
        # the TP-aware grad-norm clip.
        mark_tensor_parallel_replicated(self.lora_b)

    def forward(
        self,
        input_: torch.Tensor,
        group_sizes: List[int],
        routed_lora_mask: Optional[torch.Tensor] = None,
        active_group_sizes: Optional[List[int]] = None,
    ) -> torch.Tensor:
        output = self.base_layer(input_, group_sizes)
        if self.lora_disabled:
            return output

        # active_group_sizes is accepted for call compatibility with the
        # grouped adapter; one shared adapter needs no per-expert split.
        use_sparse_mask = (
            getattr(self, "sparse_mask_compute", False)
            and routed_lora_mask is not None
        )
        active_indices = None
        lora_input = input_
        if use_sparse_mask:
            active_indices = torch.nonzero(
                routed_lora_mask.reshape(-1), as_tuple=False
            ).flatten()
            if active_indices.numel() == 0:
                use_sparse_mask = False
                active_indices = None
            else:
                lora_input = _select_rows(input_, active_indices)

        rank_full = reduce_from_model_parallel_region(
            F.linear(lora_input, self.lora_a)
        )
        active_lora_output = scatter_to_model_parallel_region(
            F.linear(rank_full, self.lora_b)
        ) * self.scaling
        if use_sparse_mask:
            lora_output = active_lora_output.new_zeros(
                (input_.shape[0], active_lora_output.shape[-1])
            )
            lora_output = torch.index_copy(
                lora_output, 0, active_indices, active_lora_output
            )
        elif routed_lora_mask is not None:
            mask = routed_lora_mask.to(
                device=active_lora_output.device, dtype=active_lora_output.dtype
            )
            lora_output = active_lora_output * mask.reshape(-1, 1)
        elif self.lora_mask is not None:
            raise RuntimeError(
                "MoVA shared value LoRA requires the router-permuted mask; "
                "MOVAttention must pass routed_lora_mask"
            )
        else:
            lora_output = active_lora_output
        return output + lora_output


_TP_GRAD_SUM_ATTR = "_xllm_lora_tp_grad_sum"


def mark_tp_grad_sum(parameter: nn.Parameter) -> None:
    setattr(parameter, _TP_GRAD_SUM_ATTR, True)


def needs_tp_grad_sum(parameter: nn.Parameter) -> bool:
    return bool(getattr(parameter, _TP_GRAD_SUM_ATTR, False))


class SharedLoRAExpert(LoRALayer):
    """One LoRA adapter per projection shared by all routed FFN experts.

    Wraps ``xllm.modules.moe.expert.Expert`` (target name ``experts``) and adds

        h1 = silu(W1_e x + m s (x A1^T) B1^T)
        h3 =      W3_e x + m s (x A3^T) B3^T
        y  = W2_e (h1 h3) + m s ((h1 h3) A2^T) B2^T

    to every routed slot, where ``m`` is the slot's LoRA mask and ``s`` the
    LoRA scaling. The adapters are full size and replicated on every TP rank.

    Inside the expert region each TP rank processes a different set of slots,
    so each rank only sees part of the adapter gradient. The parameters are
    tagged and the trainer sums their gradients across the model-parallel
    group with :func:`sum_tp_replicated_lora_grads` after backward. That sum
    is done outside autograd so a rank that receives no slots (and never
    calls this module) cannot leave its peers waiting in a collective.
    """

    # NormalizedMoE appends the per-slot mask to its all-to-all when set.
    routes_slot_lora_mask = True

    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        if dropout != 0.0:
            raise ValueError("Shared routed-expert LoRA requires lora_dropout=0")
        weight = base_layer.weight1
        model_dim = base_layer.model_dim
        inter_dim = base_layer.inter_dim
        shapes = {
            1: (inter_dim, model_dim),
            3: (inter_dim, model_dim),
            2: (model_dim, inter_dim),
        }
        for index in (1, 3, 2):
            out_features, in_features = shapes[index]
            master_a = torch.empty(rank, in_features, device="cpu", dtype=weight.dtype)
            nn.init.kaiming_uniform_(master_a, a=math.sqrt(5))
            lora_a = nn.Parameter(master_a.to(device=weight.device))
            lora_b = nn.Parameter(
                torch.zeros(out_features, rank, device=weight.device, dtype=weight.dtype)
            )
            # Ranks may draw different A from their RNG streams; rank 0's wins.
            _broadcast_model_parallel_parameter(lora_a)
            for parameter in (lora_a, lora_b):
                mark_tensor_parallel_replicated(parameter)
                mark_tp_grad_sum(parameter)
            setattr(self, f"lora_a{index}", lora_a)
            setattr(self, f"lora_b{index}", lora_b)

    def forward(
        self,
        input_: torch.Tensor,
        group_sizes: List[int],
        slot_lora_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.lora_disabled:
            return self.base_layer(input_, group_sizes)
        if slot_lora_mask is None and self.lora_mask is not None:
            raise RuntimeError(
                "Shared routed-expert LoRA requires the per-slot mask; "
                "NormalizedMoE must pass slot_lora_mask"
            )
        mask = None
        if slot_lora_mask is not None:
            if slot_lora_mask.shape[0] != input_.shape[0]:
                raise ValueError(
                    f"Slot LoRA mask has {slot_lora_mask.shape[0]} rows for "
                    f"{input_.shape[0]} routed slots"
                )
            mask = slot_lora_mask.to(device=input_.device, dtype=input_.dtype).reshape(-1, 1)

        def lora_delta(index: int, lora_input: torch.Tensor) -> torch.Tensor:
            lora_a = getattr(self, f"lora_a{index}")
            lora_b = getattr(self, f"lora_b{index}")
            delta = F.linear(F.linear(lora_input, lora_a), lora_b) * self.scaling
            if mask is not None:
                delta = delta * mask
            return delta

        # The base expert applies the deltas itself, so this works when the
        # frozen base_layer is a nested FSDP unit whose weights are only
        # gathered inside its own forward.
        return self.base_layer(input_, group_sizes, lora_delta=lora_delta)


class TiedDirectExpertLoRA(_ShardedLoRAParallelLinear):
    """LoRA of one direct-expert projection that reuses the routed experts' adapter.

    The direct expert of a MoE layer (``moe.fc1/fc2/fc3``) and its routed experts
    (``moe.experts``) normally carry independent adapters. With tying, projection
    ``index`` (fc1 -> 1, fc2 -> 2, fc3 -> 3, the same roles as ``Expert.weight{i}``)
    of the direct expert uses the full-rank ``lora_a{index}`` / ``lora_b{index}`` of the
    layer's :class:`SharedLoRAExpert`, so one adapter serves the direct expert and all
    routed experts of the layer. This module owns no parameters.

    The usual direct-expert LoRA stores its rank split over the TP ranks (A rows, B
    columns); here each rank computes with its own rank slice of the full replicated
    adapter, with the same communication as :class:`_ShardedLoRAParallelLinear`. A rank
    therefore only produces the gradient of its own slice from this path, and the routed
    path produces the gradient of the slots it received: both are partial sums, and the
    single :func:`sum_tp_replicated_lora_grads` over the tagged routed-adapter parameters
    gives the full gradient.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int,
        alpha: float,
        dropout: float,
        routed: "SharedLoRAExpert",
        index: int,
    ) -> None:
        # Skip _ShardedLoRAParallelLinear.__init__: no adapter parameters of its own.
        LoRALayer.__init__(self, base_layer, rank, alpha, dropout)
        self._output_is_parallel()  # validate and cache before any FSDP wrap
        if dropout != 0.0:
            raise ValueError("Tied direct/routed expert LoRA requires lora_dropout=0")
        if index not in (1, 2, 3):
            raise ValueError(f"Tied projection index must be 1, 2 or 3, got {index}")
        if not isinstance(routed, SharedLoRAExpert):
            raise TypeError("Tied direct-expert LoRA needs the routed SharedLoRAExpert adapter")
        if routed.rank != rank or routed.alpha != alpha:
            raise ValueError(
                f"Routed adapter (rank {routed.rank}, alpha {routed.alpha}) differs from "
                f"the direct-expert adapter (rank {rank}, alpha {alpha})"
            )
        lora_a = getattr(routed, f"lora_a{index}")
        lora_b = getattr(routed, f"lora_b{index}")
        if tuple(lora_a.shape) != (rank, base_layer.in_features) or tuple(lora_b.shape) != (
            base_layer.out_features, rank
        ):
            raise ValueError(
                f"Routed adapter {index} has shapes {tuple(lora_a.shape)} / {tuple(lora_b.shape)}, "
                f"the direct-expert projection needs ({rank}, {base_layer.in_features}) / "
                f"({base_layer.out_features}, {rank})"
            )
        tp_size = get_model_parallel_world_size()
        self._local_rank = divide_and_check_no_remainder(rank, tp_size)
        self._tp_rank = get_model_parallel_rank()
        self._index = index
        # A plain tuple keeps the routed wrapper out of this module's children, so its
        # parameters are registered (and sharded by FSDP) only once, under moe.experts.
        self.__dict__["_routed_ref"] = (routed,)

    def _rank_slice(self) -> slice:
        return slice(self._tp_rank * self._local_rank, (self._tp_rank + 1) * self._local_rank)

    @property
    def lora_a(self) -> torch.Tensor:
        return getattr(self._routed_ref[0], f"lora_a{self._index}")[self._rank_slice()]

    @property
    def lora_b(self) -> torch.Tensor:
        return getattr(self._routed_ref[0], f"lora_b{self._index}")[:, self._rank_slice()]


def _is_moe_with_direct_experts(module: nn.Module) -> bool:
    return type(module).__name__ == "NormalizedMoE" and getattr(module, "fc1", None) is not None


@torch.no_grad()
def sum_tp_replicated_lora_grads(model: nn.Module) -> int:
    """All-reduce (SUM) over the model-parallel group the gradients of the
    parameters tagged by :func:`mark_tp_grad_sum` (the shared routed-expert
    LoRA and, under TP, the replicated rectifier parameters); returns how many
    were found.

    Call once per optimizer step on every rank, after the last backward and
    before gradient clipping. Parameters are visited in ``model.parameters()``
    order, which is the same on every TP rank, and all of them join one
    collective, including parameters without a gradient on this rank (a rank
    whose experts received no slots), which contribute zeros and receive the
    peers' sum.

    Under FSDP with ``use_orig_params=True`` each ``.grad`` is this rank's
    view of its shard of the flat-parameter gradient. TP peers build
    identical modules with identical local shapes, and the FSDP mesh puts the
    TP dimension innermost (``xllm.distributed.utils.get_device_mesh``), so
    TP peers hold the same shard index of an identically laid out flat
    parameter: their local views cover the same elements and summing them
    elementwise is the TP sum of the full gradient.
    """
    params = [p for p in model.parameters() if needs_tp_grad_sum(p)]
    world_size, group = _model_parallel_state()
    if world_size == 1 or not params:
        return len(params)
    dtypes = {p.grad.dtype for p in params if p.grad is not None}
    if len(dtypes) > 1:
        raise TypeError(f"Shared expert LoRA gradients have mixed dtypes: {dtypes}")
    dtype = dtypes.pop() if dtypes else params[0].dtype
    device = params[0].device
    flat = torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p, dtype=dtype)).reshape(-1)
        for p in params
    ]).to(device=device, dtype=dtype)
    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM, group=group)
    offset = 0
    for p in params:
        numel = p.numel()
        summed = flat[offset:offset + numel].view_as(p)
        offset += numel
        if p.grad is None:
            if numel > 0:
                p.grad = summed.clone()
        else:
            p.grad.copy_(summed)
    return len(params)


@torch.no_grad()
def check_tp_replicated_lora_params(model: nn.Module) -> Dict[str, int]:
    """Debug check: compare this rank's local values of the shared
    routed-expert LoRA parameters bit for bit with its model-parallel peers.

    Collective over the model-parallel group; call on every rank. Under FSDP
    with ``use_orig_params=True`` TP peers hold the same shard of identically
    laid out flat parameters (see :func:`sum_tp_replicated_lora_grads`), so
    their local views must match exactly. Returns ``params`` (tagged
    parameters found), ``elements`` (local elements compared) and
    ``mismatched`` (parameters whose bytes differ from model-parallel rank 0,
    or 1 for a layout mismatch).
    """
    params = [p for p in model.parameters() if needs_tp_grad_sum(p)]
    result = {
        "params": len(params),
        "elements": sum(p.numel() for p in params),
        "mismatched": 0,
    }
    world_size, group = _model_parallel_state()
    if world_size == 1:
        return result
    if params:
        device = params[0].device
    elif torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    local = torch.cat([
        p.detach().contiguous().reshape(-1).view(torch.uint8) for p in params
    ]) if params else torch.empty(0, dtype=torch.uint8, device=device)
    layout = torch.tensor([len(params), local.numel()], dtype=torch.int64, device=device)
    layouts = [torch.empty_like(layout) for _ in range(world_size)]
    torch.distributed.all_gather(layouts, layout, group=group)
    if any(not torch.equal(other, layouts[0]) for other in layouts):
        result["mismatched"] = 1
        return result
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, local, group=group)
    offset = 0
    for p in params:
        nbytes = p.numel() * p.element_size()
        mine = local[offset:offset + nbytes]
        if not torch.equal(mine, gathered[0][offset:offset + nbytes]):
            result["mismatched"] += 1
        offset += nbytes
    return result


LORA_EXPERT_MODES = ("per_expert", "shared")


def _make_lora_module(
    module: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    expert_mode: str = "per_expert",
) -> Optional[LoRALayer]:
    if isinstance(module, LoRALayer):
        return None
    module_type = type(module).__name__
    if module_type == "ColumnParallelLinear":
        return ShardedLoRAColumnParallelLinear(module, rank, alpha, dropout)
    if module_type == "RowParallelLinear":
        return ShardedLoRARowParallelLinear(module, rank, alpha, dropout)
    if module_type == "GroupRowParallelLinear":
        if expert_mode == "shared":
            return SharedLoRAGroupRowParallelLinear(module, rank, alpha, dropout)
        return ShardedLoRAGroupRowParallelLinear(module, rank, alpha, dropout)
    if module_type == "Expert" and expert_mode == "shared":
        return SharedLoRAExpert(module, rank, alpha, dropout)
    return None


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: str,
    freeze_base: bool = True,
    train_bias: str = "none",
    sparse_mask_compute: bool = False,
    expert_mode: str = "per_expert",
    tie_direct_routed: bool = False,
) -> Dict[str, object]:
    """Replace selected xLLM TP linears with fully TP-sharded LoRA layers.

    ``expert_mode="shared"`` gives MoVA's routed value experts one adapter
    shared by all experts instead of one adapter per expert.

    ``tie_direct_routed=True`` (needs the ``experts`` target) makes the direct expert of
    each MoE layer (``moe.fc1/fc2/fc3``, for the projections named in the targets) use
    the routed experts' adapter of that layer instead of an adapter of its own; see
    :class:`TiedDirectExpertLoRA`. The default keeps the independent adapters.
    """

    if expert_mode not in LORA_EXPERT_MODES:
        raise ValueError(f"Unknown LoRA expert mode: {expert_mode}")

    if not lora_enabled(rank):
        return {
            "enabled": False,
            "replaced_modules": 0,
            **lora_parameter_summary(model),
        }

    targets = _parse_target_modules(target_modules)
    if not targets:
        raise ValueError("LoRA is enabled, but no target modules were specified.")
    # Routed FFN experts are only adapted when named explicitly (not through
    # all_linear), and only with one adapter shared by all experts.
    adapt_routed_experts = "experts" in targets
    if adapt_routed_experts and expert_mode != "shared":
        raise ValueError("The LoRA target 'experts' requires expert_mode='shared'")
    if tie_direct_routed and not adapt_routed_experts:
        raise ValueError("Tying the direct expert to the routed adapter requires the LoRA target 'experts'")

    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if name == "" or ".base_layer" in name:
            continue
        if not _matches_target(name, targets):
            continue
        if type(module).__name__ == "Expert" and not adapt_routed_experts:
            continue
        if tie_direct_routed:
            owner, leaf_name = _get_parent_module(model, name)
            if leaf_name in ("fc1", "fc2", "fc3") and _is_moe_with_direct_experts(owner):
                continue  # wrapped below, onto the routed adapter
        lora_module = _make_lora_module(
            module, rank, alpha, dropout, expert_mode=expert_mode
        )
        if lora_module is None:
            continue
        lora_module.lora_module_id = len(replaced)
        lora_module.sparse_mask_compute = bool(sparse_mask_compute)
        parent, child_name = _get_parent_module(model, name)
        setattr(parent, child_name, lora_module)
        replaced.append(name)

    if tie_direct_routed:
        for moe_name, moe in list(model.named_modules()):
            if not _is_moe_with_direct_experts(moe):
                continue
            routed = moe.experts
            if not isinstance(routed, SharedLoRAExpert):
                raise ValueError(f"{moe_name or 'moe'}: tying needs the routed experts to carry the shared adapter")
            for index, attr in ((1, "fc1"), (2, "fc2"), (3, "fc3")):
                projection = f"{moe_name}.{attr}" if moe_name else attr
                if not _matches_target(projection, targets):
                    continue
                tied = TiedDirectExpertLoRA(getattr(moe, attr), rank, alpha, dropout, routed, index)
                tied.lora_module_id = len(replaced)
                tied.sparse_mask_compute = bool(sparse_mask_compute)
                setattr(moe, attr, tied)
                replaced.append(projection)

    if not replaced:
        raise ValueError(
            f"Sharded LoRA targets {targets} did not match any xLLM TP linear modules."
        )

    if freeze_base:
        mark_only_lora_as_trainable(model, train_bias=train_bias)

    summary = lora_parameter_summary(model)
    result = {
        "enabled": True,
        "layout": "a_column_b_row",
        "dropout_position": "after_lora_a",
        "replaced_modules": len(replaced),
        "target_modules": replaced,
        **summary,
    }
    if expert_mode != "per_expert":
        result["expert_mode"] = expert_mode
    return result


__all__ = [
    "ShardedLoRAColumnParallelLinear",
    "ShardedLoRARowParallelLinear",
    "ShardedLoRAGroupRowParallelLinear",
    "SharedLoRAGroupRowParallelLinear",
    "SharedLoRAExpert",
    "TiedDirectExpertLoRA",
    "apply_lora",
    "disable_lora",
    "mark_tp_grad_sum",
    "sum_tp_replicated_lora_grads",
    "check_tp_replicated_lora_params",
]
