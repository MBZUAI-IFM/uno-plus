import importlib
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from xllm.lora import (
    LoRAColumnParallelLinear,
    LoRARowParallelLinear,
    derive_lora_dropout_seed,
    lora_dropout_seed,
    synchronize_lora_dropout_seed,
)
from xllm.modules.fused_ops.memory_efficient_dropout import (
    memory_efficient_dropout_with_rng_state,
)
from xllm.modules.model_parallel.layers import ColumnParallelLinear, RowParallelLinear


def _install_test_model_parallel_group(world_size: int) -> None:
    initialize = importlib.import_module("xllm.distributed.initialize")
    initialize._MODEL_PARALLEL_GROUP = dist.group.WORLD
    initialize._MODEL_PARALLEL_WORLD_SIZE = world_size
    initialize._MODEL_PARALLEL_RANK = dist.get_rank()


def _assert_replicated(tensor: torch.Tensor, world_size: int) -> None:
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    for replica in gathered[1:]:
        torch.testing.assert_close(replica, gathered[0], rtol=0.0, atol=0.0)


def _dropout_from_seed(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    return memory_efficient_dropout_with_rng_state(
        x,
        p,
        True,
        generator.get_state(),
    )


def _column_parallel_check(rank: int, world_size: int) -> None:
    torch.manual_seed(100 + rank)
    base = ColumnParallelLinear(
        in_features=4,
        out_features=6,
        bias=False,
        disable_input_reduce=True,
        gather_output=False,
    ).double()
    base.weight.requires_grad_(False)
    layer = LoRAColumnParallelLinear(base, rank=2, alpha=2.0, dropout=0.0)

    # lora_a is initialized from different per-rank RNG streams, then broadcast.
    _assert_replicated(layer.lora_a.detach(), world_size)

    full_a = torch.tensor(
        [[0.2, -0.3, 0.5, 0.7], [-0.4, 0.6, 0.1, -0.2]],
        dtype=torch.double,
    )
    full_b = torch.tensor(
        [[0.3, -0.7], [0.2, 0.4], [-0.5, 0.9], [0.8, -0.1], [0.6, 0.2], [-0.3, -0.4]],
        dtype=torch.double,
    )
    x = torch.tensor(
        [[0.1, 0.4, -0.2, 0.8], [-0.5, 0.7, 0.3, -0.6]],
        dtype=torch.double,
    )
    grad_output = torch.tensor(
        [[0.4, -0.6, 0.3, 0.9, -0.2, 0.5], [-0.7, 0.1, 0.8, -0.4, 0.6, -0.3]],
        dtype=torch.double,
    )
    output_slice = slice(rank * 3, (rank + 1) * 3)

    with torch.no_grad():
        base.weight.zero_()
        layer.lora_a.copy_(full_a)
        layer.lora_b.copy_(full_b[output_slice])

    output = layer(x)
    loss = (output * grad_output[:, output_slice]).sum()
    loss.backward()

    dense_a = full_a.clone().requires_grad_(True)
    dense_b = full_b.clone().requires_grad_(True)
    dense_output = torch.nn.functional.linear(torch.nn.functional.linear(x, dense_a), dense_b)
    dense_loss = (dense_output * grad_output).sum()
    dense_loss.backward()

    torch.testing.assert_close(output, dense_output.detach()[:, output_slice])
    torch.testing.assert_close(layer.lora_a.grad, dense_a.grad)
    torch.testing.assert_close(layer.lora_b.grad, dense_b.grad[output_slice])

    optimizer = torch.optim.SGD([layer.lora_a, layer.lora_b], lr=0.05)
    optimizer.step()
    _assert_replicated(layer.lora_a.detach(), world_size)
    torch.testing.assert_close(layer.lora_a, full_a - 0.05 * dense_a.grad)


def _column_parallel_dropout_check(rank: int, world_size: int) -> None:
    torch.manual_seed(700 + rank)
    base = ColumnParallelLinear(
        in_features=8,
        out_features=6,
        bias=False,
        disable_input_reduce=True,
        gather_output=False,
    ).double()
    base.weight.requires_grad_(False)
    layer = LoRAColumnParallelLinear(base, rank=2, alpha=2.0, dropout=0.5)
    layer.lora_module_id = 5

    full_a = torch.tensor(
        [
            [0.2, -0.3, 0.5, 0.7, -0.1, 0.4, 0.6, -0.2],
            [-0.4, 0.6, 0.1, -0.2, 0.8, -0.5, 0.3, 0.9],
        ],
        dtype=torch.double,
    )
    full_b = torch.tensor(
        [[0.3, -0.7], [0.2, 0.4], [-0.5, 0.9], [0.8, -0.1], [0.6, 0.2], [-0.3, -0.4]],
        dtype=torch.double,
    )
    x = torch.tensor(
        [
            [0.1, 0.4, -0.2, 0.8, -0.7, 0.3, 0.5, -0.9],
            [-0.5, 0.7, 0.3, -0.6, 0.2, 0.9, -0.4, 0.1],
        ],
        dtype=torch.double,
    )
    grad_output = torch.tensor(
        [[0.4, -0.6, 0.3, 0.9, -0.2, 0.5], [-0.7, 0.1, 0.8, -0.4, 0.6, -0.3]],
        dtype=torch.double,
    )
    output_slice = slice(rank * 3, (rank + 1) * 3)
    context_seed = synchronize_lora_dropout_seed(layer, x.device)
    assert context_seed is not None
    gathered_seeds = [torch.zeros((), dtype=torch.int64) for _ in range(world_size)]
    dist.all_gather(gathered_seeds, torch.tensor(context_seed, dtype=torch.int64))
    for shared_seed in gathered_seeds[1:]:
        torch.testing.assert_close(shared_seed, gathered_seeds[0], rtol=0.0, atol=0.0)
    dropout_seed = derive_lora_dropout_seed(context_seed, layer.lora_module_id, 0)
    dropped_x = _dropout_from_seed(x, 0.5, dropout_seed).detach()

    with torch.no_grad():
        base.weight.zero_()
        layer.lora_a.copy_(full_a)
        layer.lora_b.copy_(full_b[output_slice])

    global_rng_before = torch.get_rng_state().clone()
    with lora_dropout_seed(layer, context_seed):
        output = layer(x)
    torch.testing.assert_close(torch.get_rng_state(), global_rng_before)
    loss = (output * grad_output[:, output_slice]).sum()
    loss.backward()

    dense_a = full_a.clone().requires_grad_(True)
    dense_b = full_b.clone().requires_grad_(True)
    dense_output = torch.nn.functional.linear(
        torch.nn.functional.linear(dropped_x, dense_a),
        dense_b,
    )
    dense_loss = (dense_output * grad_output).sum()
    dense_loss.backward()

    torch.testing.assert_close(output, dense_output.detach()[:, output_slice])
    torch.testing.assert_close(layer.lora_a.grad, dense_a.grad)
    torch.testing.assert_close(layer.lora_b.grad, dense_b.grad[output_slice])

    expected_a_grad = layer.lora_a.grad.detach().clone()
    expected_b_grad = layer.lora_b.grad.detach().clone()
    layer.lora_a.grad = None
    layer.lora_b.grad = None

    x_checkpoint = x.clone().requires_grad_(True)

    def context_fn():
        return (
            lora_dropout_seed(layer, context_seed),
            lora_dropout_seed(layer, context_seed),
        )

    checkpoint_output = checkpoint(
        layer,
        x_checkpoint,
        use_reentrant=False,
        preserve_rng_state=True,
        context_fn=context_fn,
    )
    checkpoint_loss = (
        checkpoint_output * grad_output[:, output_slice]
    ).sum()
    checkpoint_loss.backward()

    torch.testing.assert_close(checkpoint_output, output.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(layer.lora_a.grad, expected_a_grad)
    torch.testing.assert_close(layer.lora_b.grad, expected_b_grad)


def _row_parallel_check(rank: int, world_size: int) -> None:
    base = RowParallelLinear(
        in_features=4,
        out_features=6,
        bias=False,
        input_is_parallel=True,
        parallel_output=False,
    ).double()
    base.weight.requires_grad_(False)
    layer = LoRARowParallelLinear(base, rank=2, alpha=2.0, dropout=0.0)

    full_a = torch.tensor(
        [[0.2, -0.3, 0.5, 0.7], [-0.4, 0.6, 0.1, -0.2]],
        dtype=torch.double,
    )
    full_b = torch.tensor(
        [[0.3, -0.7], [0.2, 0.4], [-0.5, 0.9], [0.8, -0.1], [0.6, 0.2], [-0.3, -0.4]],
        dtype=torch.double,
    )
    x = torch.tensor(
        [[0.1, 0.4, -0.2, 0.8], [-0.5, 0.7, 0.3, -0.6]],
        dtype=torch.double,
    )
    grad_output = torch.tensor(
        [[0.4, -0.6, 0.3, 0.9, -0.2, 0.5], [-0.7, 0.1, 0.8, -0.4, 0.6, -0.3]],
        dtype=torch.double,
    )
    input_slice = slice(rank * 2, (rank + 1) * 2)

    with torch.no_grad():
        base.weight.zero_()
        layer.lora_a.copy_(full_a[:, input_slice])
        layer.lora_b.copy_(full_b)

    output = layer(x[:, input_slice])
    loss = (output * grad_output).sum()
    loss.backward()

    dense_a = full_a.clone().requires_grad_(True)
    dense_b = full_b.clone().requires_grad_(True)
    dense_output = torch.nn.functional.linear(torch.nn.functional.linear(x, dense_a), dense_b)
    dense_loss = (dense_output * grad_output).sum()
    dense_loss.backward()

    torch.testing.assert_close(output, dense_output.detach())
    torch.testing.assert_close(layer.lora_a.grad, dense_a.grad[:, input_slice])
    torch.testing.assert_close(layer.lora_b.grad, dense_b.grad)

    optimizer = torch.optim.SGD([layer.lora_a, layer.lora_b], lr=0.05)
    optimizer.step()
    _assert_replicated(layer.lora_b.detach(), world_size)
    torch.testing.assert_close(layer.lora_b, full_b - 0.05 * dense_b.grad)


def _row_parallel_dropout_check(rank: int, world_size: int) -> None:
    base = RowParallelLinear(
        in_features=4,
        out_features=6,
        bias=False,
        input_is_parallel=True,
        parallel_output=False,
    ).double()
    base.weight.requires_grad_(False)
    layer = LoRARowParallelLinear(base, rank=2, alpha=2.0, dropout=0.5)

    full_a = torch.tensor(
        [[0.2, -0.3, 0.5, 0.7], [-0.4, 0.6, 0.1, -0.2]],
        dtype=torch.double,
    )
    full_b = torch.tensor(
        [[0.3, -0.7], [0.2, 0.4], [-0.5, 0.9], [0.8, -0.1], [0.6, 0.2], [-0.3, -0.4]],
        dtype=torch.double,
    )
    x = torch.tensor(
        [[0.1, 0.4, -0.2, 0.8], [-0.5, 0.7, 0.3, -0.6]],
        dtype=torch.double,
    )
    grad_output = torch.tensor(
        [[0.4, -0.6, 0.3, 0.9, -0.2, 0.5], [-0.7, 0.1, 0.8, -0.4, 0.6, -0.3]],
        dtype=torch.double,
    )
    input_slice = slice(rank * 2, (rank + 1) * 2)
    local_x = x[:, input_slice]

    with torch.no_grad():
        base.weight.zero_()
        layer.lora_a.copy_(full_a[:, input_slice])
        layer.lora_b.copy_(full_b)

    torch.manual_seed(4000 + rank)
    local_rng_state = torch.get_rng_state().clone()
    output = layer(local_x)
    expected_local_x = memory_efficient_dropout_with_rng_state(
        local_x,
        0.5,
        True,
        local_rng_state,
    ).detach()
    gathered_x = [torch.empty_like(expected_local_x) for _ in range(world_size)]
    dist.all_gather(gathered_x, expected_local_x)
    dropped_x = torch.cat(gathered_x, dim=-1)

    loss = (output * grad_output).sum()
    loss.backward()

    dense_a = full_a.clone().requires_grad_(True)
    dense_b = full_b.clone().requires_grad_(True)
    dense_output = torch.nn.functional.linear(
        torch.nn.functional.linear(dropped_x, dense_a),
        dense_b,
    )
    dense_loss = (dense_output * grad_output).sum()
    dense_loss.backward()

    torch.testing.assert_close(output, dense_output.detach())
    torch.testing.assert_close(layer.lora_a.grad, dense_a.grad[:, input_slice])
    torch.testing.assert_close(layer.lora_b.grad, dense_b.grad)


def _tensor_parallel_worker(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        _install_test_model_parallel_group(world_size)
        _column_parallel_check(rank, world_size)
        dist.barrier()
        _column_parallel_dropout_check(rank, world_size)
        dist.barrier()
        _row_parallel_check(rank, world_size)
        dist.barrier()
        _row_parallel_dropout_check(rank, world_size)
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_lora_gradients_and_optimizer_step_match_dense():
    world_size = 2
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-lora-tp-")
    os.close(fd)
    try:
        mp.spawn(
            _tensor_parallel_worker,
            args=(world_size, rendezvous),
            nprocs=world_size,
            join=True,
        )
    finally:
        if os.path.exists(rendezvous):
            os.unlink(rendezvous)


if __name__ == "__main__":
    test_tensor_parallel_lora_gradients_and_optimizer_step_match_dense()
