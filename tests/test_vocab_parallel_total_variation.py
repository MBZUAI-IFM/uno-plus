import importlib
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from xllm.modules.model_parallel.total_variation import (
    vocab_parallel_total_variation,
)


def _old_dense_tv(source: torch.Tensor, target: torch.Tensor, fp32: bool) -> torch.Tensor:
    if fp32:
        source = source.float()
        target = target.float()

    source_max = source.max(dim=-1).values.detach()
    source_shifted = source - source_max.unsqueeze(-1)
    source_log_probs = source_shifted - source_shifted.exp().sum(
        dim=-1
    ).log().unsqueeze(-1)

    target_max = target.max(dim=-1).values.detach()
    target_shifted = target - target_max.unsqueeze(-1)
    target_log_probs = target_shifted - target_shifted.exp().sum(
        dim=-1
    ).log().unsqueeze(-1)
    return (
        source_log_probs.exp() - target_log_probs.exp()
    ).abs().sum(dim=-1)


def test_vocab_parallel_tv_matches_old_forward_and_dense_gradient():
    torch.manual_seed(31)
    source_data = torch.randn(4, 17, dtype=torch.float64)
    target = torch.randn(4, 17, dtype=torch.float64, requires_grad=True)
    loss_weights = torch.tensor([0.3, 1.7, -0.2, 0.8], dtype=torch.float64)

    source = source_data.clone().requires_grad_(True)
    actual = vocab_parallel_total_variation(
        source,
        target,
        fp32=False,
    )
    old_value = _old_dense_tv(source_data, target.detach(), fp32=False)
    torch.testing.assert_close(actual, old_value, rtol=0.0, atol=0.0)
    (actual * loss_weights).sum().backward()

    reference_source = source_data.clone().requires_grad_(True)
    reference_target_probs = target.detach().softmax(dim=-1)
    expected = (
        reference_source.softmax(dim=-1) - reference_target_probs
    ).abs().sum(dim=-1)
    (expected * loss_weights).sum().backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(source.grad, reference_source.grad)
    assert target.grad is None


def test_vocab_parallel_tv_checkpoint_matches_non_checkpoint_gradient():
    torch.manual_seed(37)
    source_data = torch.randn(3, 13, dtype=torch.float64)
    target = torch.randn(3, 13, dtype=torch.float64)
    loss_weights = torch.tensor([1.0, -0.4, 0.7], dtype=torch.float64)

    source = source_data.clone().requires_grad_(True)
    direct = vocab_parallel_total_variation(source, target, fp32=False)
    (direct * loss_weights).sum().backward()
    direct_gradient = source.grad.detach().clone()

    checkpoint_source = source_data.clone().requires_grad_(True)
    checkpoint_value = checkpoint(
        lambda logits, fixed_target: vocab_parallel_total_variation(
            logits,
            fixed_target,
            fp32=False,
        ),
        checkpoint_source,
        target,
        use_reentrant=False,
    )
    (checkpoint_value * loss_weights).sum().backward()

    torch.testing.assert_close(checkpoint_value, direct)
    torch.testing.assert_close(checkpoint_source.grad, direct_gradient)


def test_vocab_parallel_tv_zero_at_equal_distributions_and_rejects_bad_inputs():
    logits = torch.randn(2, 9, dtype=torch.float64, requires_grad=True)
    target = logits.detach().clone().requires_grad_(True)
    value = vocab_parallel_total_variation(logits, target, fp32=False)
    value.sum().backward()

    torch.testing.assert_close(value, torch.zeros_like(value), rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        logits.grad,
        torch.zeros_like(logits),
        rtol=0.0,
        atol=0.0,
    )
    assert target.grad is None

    try:
        vocab_parallel_total_variation(
            torch.randn(2, 5),
            torch.randn(2, 6),
        )
    except ValueError as exc:
        assert "identical local shapes" in str(exc)
    else:
        raise AssertionError("Expected mismatched local shapes to raise ValueError")

    try:
        vocab_parallel_total_variation(
            torch.ones(2, 5, dtype=torch.long),
            torch.ones(2, 5, dtype=torch.long),
        )
    except TypeError as exc:
        assert "floating-point logits" in str(exc)
    else:
        raise AssertionError("Expected integer logits to raise TypeError")


def test_vocab_parallel_tv_is_finite_for_extreme_logits():
    source = torch.tensor(
        [[1000.0, -1000.0, 0.0], [-900.0, 800.0, 100.0]],
        requires_grad=True,
    )
    target = torch.tensor(
        [[-1000.0, 1000.0, 0.0], [700.0, -800.0, 200.0]],
        requires_grad=True,
    )
    value = vocab_parallel_total_variation(source, target, fp32=True)
    value.sum().backward()

    assert torch.isfinite(value).all()
    assert torch.isfinite(source.grad).all()
    assert target.grad is None


def _install_test_model_parallel_group(world_size: int) -> None:
    initialize = importlib.import_module("xllm.distributed.initialize")
    initialize._MODEL_PARALLEL_GROUP = dist.group.WORLD
    initialize._MODEL_PARALLEL_WORLD_SIZE = world_size
    initialize._MODEL_PARALLEL_RANK = dist.get_rank()


def _distributed_tv_worker(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        _install_test_model_parallel_group(world_size)
        torch.manual_seed(43)
        full_source_data = torch.randn(3, 16, dtype=torch.float64)
        full_target_data = torch.randn(3, 16, dtype=torch.float64)
        loss_weights = torch.tensor([0.4, 1.3, -0.6], dtype=torch.float64)
        shard_size = full_source_data.shape[-1] // world_size
        shard = slice(rank * shard_size, (rank + 1) * shard_size)

        local_source = full_source_data[:, shard].clone().requires_grad_(True)
        local_target = full_target_data[:, shard].clone().requires_grad_(True)
        actual = vocab_parallel_total_variation(
            local_source,
            local_target,
            fp32=False,
        )
        (actual * loss_weights).sum().backward()

        dense_source = full_source_data.clone().requires_grad_(True)
        dense_target = full_target_data.clone().requires_grad_(True)
        expected = (
            dense_source.softmax(dim=-1)
            - dense_target.detach().softmax(dim=-1)
        ).abs().sum(dim=-1)
        (expected * loss_weights).sum().backward()

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(local_source.grad, dense_source.grad[:, shard])
        assert local_target.grad is None
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_tv_tp2_value_and_gradient_match_dense():
    world_size = 2
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-tv-tp-")
    os.close(fd)
    try:
        mp.spawn(
            _distributed_tv_worker,
            args=(world_size, rendezvous),
            nprocs=world_size,
            join=True,
        )
    finally:
        if os.path.exists(rendezvous):
            os.unlink(rendezvous)


if __name__ == "__main__":
    test_vocab_parallel_tv_matches_old_forward_and_dense_gradient()
    test_vocab_parallel_tv_checkpoint_matches_non_checkpoint_gradient()
    test_vocab_parallel_tv_zero_at_equal_distributions_and_rejects_bad_inputs()
    test_vocab_parallel_tv_is_finite_for_extreme_logits()
    test_vocab_parallel_tv_tp2_value_and_gradient_match_dense()
    print("PASS vocab-parallel total variation tests")
