import importlib
import math
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import ShardingStrategy

from xllm.distributed.fully_sharded_data_parallel import FullyShardedDataParallel
from xllm.lora import LoRAColumnParallelLinear, LoRARowParallelLinear
from xllm.modules.model_parallel.layers import ColumnParallelLinear, RowParallelLinear
from xllm.parameter_layout import (
    is_tensor_parallel_replicated,
    mark_tensor_parallel_replicated,
)


def _install_test_model_parallel_group(group, world_size: int) -> None:
    initialize = importlib.import_module("xllm.distributed.initialize")
    initialize._MODEL_PARALLEL_GROUP = group
    initialize._MODEL_PARALLEL_WORLD_SIZE = world_size
    initialize._MODEL_PARALLEL_RANK = dist.get_rank(group)


def _slice_for_rank(tensor: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    start = tensor.numel() * rank // world_size
    end = tensor.numel() * (rank + 1) // world_size
    return tensor.flatten()[start:end].clone()


class _FakeFSDP:
    def __init__(
        self,
        params,
        fsdp_group,
        tp_group,
        tp_world_size: int,
    ) -> None:
        self._is_root = True
        self._zero_scalar = torch.tensor(0.0)
        self.compute_device = torch.device("cpu")
        self.process_group = fsdp_group
        self.model_parallel_process_group = tp_group
        self.model_parallel_world_size = tp_world_size
        self.cpu_offload = SimpleNamespace(offload_params=False)
        flat_param = SimpleNamespace(_params=list(params))
        self._all_handles = [
            SimpleNamespace(
                uses_sharded_strategy=True,
                _use_orig_params=True,
                flat_param=flat_param,
            )
        ]
        self._params = list(params)

    def _assert_state(self, state) -> None:
        del state

    def parameters(self):
        return iter(self._params)


class _SumTPGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_: torch.Tensor, group, world_size: int):
        ctx.group = group
        ctx.world_size = world_size
        return input_

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.world_size > 1:
            grad_output = grad_output.contiguous()
            dist.all_reduce(grad_output, group=ctx.group)
        return grad_output, None, None


class _TinyTPModel(torch.nn.Module):
    def __init__(self, tp_group, tp_size: int) -> None:
        super().__init__()
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_sharded = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.tp_replicated = torch.nn.Parameter(
            torch.zeros(2, dtype=torch.float32)
        )
        mark_tensor_parallel_replicated(self.tp_replicated)

    def forward(self) -> torch.Tensor:
        tp_rank = dist.get_rank(self.tp_group) if self.tp_size > 1 else 0
        sharded_coefficient = torch.tensor(
            [3.0, 4.0] if tp_rank == 0 else [0.0, 0.0],
            dtype=torch.float32,
        )
        replicated_coefficient = torch.tensor(
            [6.0 / self.tp_size, 8.0 / self.tp_size],
            dtype=torch.float32,
        )
        replicated = _SumTPGradient.apply(
            self.tp_replicated,
            self.tp_group,
            self.tp_size,
        )
        return (
            self.tp_sharded.dot(sharded_coefficient)
            + replicated.dot(replicated_coefficient)
        )


def _clip_grad_norm(
    fake_fsdp: _FakeFSDP,
    max_norm: float,
    norm_type: float = 2.0,
) -> float:
    with patch(
        "xllm.distributed.fully_sharded_data_parallel._lazy_init",
        lambda *_args, **_kwargs: None,
    ):
        return FullyShardedDataParallel.clip_grad_norm_(
            fake_fsdp,
            max_norm,
            norm_type,
        )


def _build_parallel_groups(world_size: int):
    rank = dist.get_rank()
    layouts = {}
    for tp_size in (1, 2, 4, 8):
        assert world_size % tp_size == 0
        dp_size = world_size // tp_size
        local_tp_group = None
        local_dp_group = None

        for dp_rank in range(dp_size):
            ranks = [dp_rank * tp_size + tp_rank for tp_rank in range(tp_size)]
            group = dist.new_group(ranks)
            if rank in ranks:
                local_tp_group = group

        for tp_rank in range(tp_size):
            ranks = [dp_rank * tp_size + tp_rank for dp_rank in range(dp_size)]
            group = dist.new_group(ranks)
            if rank in ranks:
                local_dp_group = group

        assert local_tp_group is not None
        assert local_dp_group is not None
        layouts[tp_size] = (local_tp_group, local_dp_group)
    return layouts


def _check_lora_layout_metadata(tp_group, tp_size: int) -> None:
    _install_test_model_parallel_group(tp_group, tp_size)

    column_base = ColumnParallelLinear(
        in_features=8,
        out_features=8,
        bias=False,
        disable_input_reduce=True,
        gather_output=False,
    ).float()
    column = LoRAColumnParallelLinear(
        column_base,
        rank=2,
        alpha=2.0,
        dropout=0.0,
    )
    assert is_tensor_parallel_replicated(column.lora_a)
    assert not is_tensor_parallel_replicated(column.lora_b)
    assert not is_tensor_parallel_replicated(column.weight)

    row_base = RowParallelLinear(
        in_features=8,
        out_features=8,
        bias=False,
        input_is_parallel=True,
        parallel_output=False,
    ).float()
    row = LoRARowParallelLinear(
        row_base,
        rank=2,
        alpha=2.0,
        dropout=0.0,
    )
    assert not is_tensor_parallel_replicated(row.lora_a)
    assert is_tensor_parallel_replicated(row.lora_b)
    assert not is_tensor_parallel_replicated(row.weight)

    column_state = column.state_dict()
    row_state = row.state_dict()
    assert all("tensor_parallel_replicated" not in key for key in column_state)
    assert all("tensor_parallel_replicated" not in key for key in row_state)

    new_column = LoRAColumnParallelLinear(
        ColumnParallelLinear(
            in_features=8,
            out_features=8,
            bias=False,
            disable_input_reduce=True,
            gather_output=False,
        ).float(),
        rank=2,
        alpha=2.0,
        dropout=0.0,
    )
    new_row = LoRARowParallelLinear(
        RowParallelLinear(
            in_features=8,
            out_features=8,
            bias=False,
            input_is_parallel=True,
            parallel_output=False,
        ).float(),
        rank=2,
        alpha=2.0,
        dropout=0.0,
    )
    new_column.load_state_dict(column_state, strict=True)
    new_row.load_state_dict(row_state, strict=True)
    assert is_tensor_parallel_replicated(new_column.lora_a)
    assert is_tensor_parallel_replicated(new_row.lora_b)


def _check_norm_for_layout(tp_size: int, tp_group, fsdp_group) -> None:
    tp_rank = dist.get_rank(tp_group)
    fsdp_rank = dist.get_rank(fsdp_group)
    fsdp_size = dist.get_world_size(fsdp_group)

    # The global TP-sharded gradient is [3, 4, 0, ..., 0], whose squared
    # norm is 25 for every tested TP size. The replicated gradient [6, 8]
    # has squared norm 100 and must be counted once per TP group.
    full_tp_sharded_grad = torch.tensor(
        [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    full_tp_replicated_grad = torch.tensor([6.0, 8.0], dtype=torch.float32)

    tp_local_grad = _slice_for_rank(full_tp_sharded_grad, tp_rank, tp_size)
    fsdp_local_tp_sharded_grad = _slice_for_rank(
        tp_local_grad,
        fsdp_rank,
        fsdp_size,
    )
    fsdp_local_tp_replicated_grad = _slice_for_rank(
        full_tp_replicated_grad,
        fsdp_rank,
        fsdp_size,
    )

    tp_sharded = torch.nn.Parameter(torch.zeros_like(fsdp_local_tp_sharded_grad))
    tp_replicated = torch.nn.Parameter(
        torch.zeros_like(fsdp_local_tp_replicated_grad)
    )
    mark_tensor_parallel_replicated(tp_replicated)

    original_tp_sharded_grad = fsdp_local_tp_sharded_grad.clone()
    original_tp_replicated_grad = fsdp_local_tp_replicated_grad.clone()
    tp_sharded.grad = original_tp_sharded_grad.clone()
    tp_replicated.grad = original_tp_replicated_grad.clone()

    fake_fsdp = _FakeFSDP(
        [tp_sharded, tp_replicated],
        fsdp_group=fsdp_group,
        tp_group=tp_group,
        tp_world_size=tp_size,
    )

    expected_norm = torch.tensor(125.0, dtype=torch.float32).sqrt().item()
    returned_norm = _clip_grad_norm(fake_fsdp, max_norm=12.0)
    assert returned_norm == expected_norm
    torch.testing.assert_close(
        tp_sharded.grad,
        original_tp_sharded_grad,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        tp_replicated.grad,
        original_tp_replicated_grad,
        rtol=0.0,
        atol=0.0,
    )

    # A threshold of 5 exercises the scaling path. The correct coefficient
    # uses sqrt(125), independent of TP size.
    returned_norm = _clip_grad_norm(fake_fsdp, max_norm=5.0)
    assert returned_norm == expected_norm
    expected_coef = (
        torch.tensor(5.0, dtype=torch.float32)
        / (torch.tensor(expected_norm, dtype=torch.float32) + 1e-6)
    ).to(torch.float32)
    torch.testing.assert_close(
        tp_sharded.grad,
        original_tp_sharded_grad * expected_coef,
    )
    torch.testing.assert_close(
        tp_replicated.grad,
        original_tp_replicated_grad * expected_coef,
    )

    gathered_norms = [
        torch.zeros((), dtype=torch.float32) for _ in range(tp_size)
    ]
    dist.all_gather(
        gathered_norms,
        torch.tensor(returned_norm, dtype=torch.float32),
        group=tp_group,
    )
    for gathered_norm in gathered_norms:
        assert gathered_norm.item() == expected_norm

    # Unmarked parameters retain the original TP-sharded behavior. This is
    # the non-LoRA/backward-compatibility path.
    unmarked = torch.nn.Parameter(torch.zeros_like(fsdp_local_tp_sharded_grad))
    unmarked.grad = original_tp_sharded_grad.clone()
    unmarked_fsdp = _FakeFSDP(
        [unmarked],
        fsdp_group=fsdp_group,
        tp_group=tp_group,
        tp_world_size=tp_size,
    )
    assert _clip_grad_norm(unmarked_fsdp, max_norm=12.0) == 5.0
    torch.testing.assert_close(
        unmarked.grad,
        original_tp_sharded_grad,
        rtol=0.0,
        atol=0.0,
    )

    # Replicated values do not alter an infinity norm, so this remains on the
    # original MAX-reduction path.
    tp_sharded.grad = original_tp_sharded_grad.clone()
    tp_replicated.grad = original_tp_replicated_grad.clone()
    assert _clip_grad_norm(
        fake_fsdp,
        max_norm=12.0,
        norm_type=math.inf,
    ) == 8.0


def _check_actual_fsdp_norm_for_layout(
    tp_size: int,
    tp_group,
    fsdp_group,
) -> None:
    initialize = importlib.import_module("xllm.distributed.initialize")
    initialize._MODEL_PARALLEL_GROUP = tp_group if tp_size > 1 else None
    initialize._MODEL_PARALLEL_WORLD_SIZE = tp_size
    initialize._MODEL_PARALLEL_RANK = (
        dist.get_rank(tp_group) if tp_size > 1 else 0
    )
    initialize._DATA_PARALLEL_GROUP = fsdp_group
    initialize._DATA_PARALLEL_WORLD_SIZE = dist.get_world_size(fsdp_group)
    initialize._DATA_PARALLEL_RANK = dist.get_rank(fsdp_group)
    initialize._CONTEXT_PARALLEL_GROUP = None
    initialize._CONTEXT_PARALLEL_WORLD_SIZE = 1
    initialize._CONTEXT_PARALLEL_RANK = 0

    model = _TinyTPModel(tp_group, tp_size)
    wrapped = FullyShardedDataParallel(
        model,
        process_group=fsdp_group,
        model_parallel_process_group=tp_group if tp_size > 1 else None,
        use_orig_params=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=torch.device("cpu"),
    )
    wrapped().backward()

    expected_norm = torch.tensor(125.0, dtype=torch.float32).sqrt().item()
    assert wrapped.clip_grad_norm_(12.0) == expected_norm
    assert wrapped.clip_grad_norm_(5.0) == expected_norm

    post_clip_norm = wrapped.clip_grad_norm_(math.inf)
    expected_post_clip_norm = 5.0 * expected_norm / (expected_norm + 1e-6)
    assert math.isclose(post_clip_norm, expected_post_clip_norm, abs_tol=1e-6)


def _worker(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        layouts = _build_parallel_groups(world_size)
        tp_group, _ = layouts[8]
        _check_lora_layout_metadata(tp_group, tp_size=8)
        dist.barrier()

        for tp_size in (1, 2, 4, 8):
            tp_group, fsdp_group = layouts[tp_size]
            _check_norm_for_layout(tp_size, tp_group, fsdp_group)
            dist.barrier()
            _check_actual_fsdp_norm_for_layout(tp_size, tp_group, fsdp_group)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_lora_tp_replicated_norm_is_invariant_across_tp_sizes():
    world_size = 8
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-lora-tp-norm-")
    os.close(fd)
    try:
        mp.spawn(
            _worker,
            args=(world_size, rendezvous),
            nprocs=world_size,
            join=True,
        )
    finally:
        if os.path.exists(rendezvous):
            os.unlink(rendezvous)


def test_expected_regression_values_distinguish_fixed_and_duplicated_norms():
    correct_norm = math.sqrt(25.0 + 100.0)
    assert correct_norm < 12.0
    for tp_size in (2, 4, 8):
        duplicated_norm = math.sqrt(25.0 + tp_size * 100.0)
        assert duplicated_norm > 12.0


if __name__ == "__main__":
    test_lora_tp_replicated_norm_is_invariant_across_tp_sizes()
    test_expected_regression_values_distinguish_fixed_and_duplicated_norms()
