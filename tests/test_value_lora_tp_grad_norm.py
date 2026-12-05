"""TP=2 grad-norm check for MoVA's grouped value-expert LoRA.

``lora_b`` of the grouped value LoRA is replicated on every TP rank with
identical gradients. ``clip_grad_norm_`` must count it once, otherwise the
norm is overstated by up to sqrt(TP) (exactly sqrt(2) at TP=2 with B=0).
"""

import math
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from test_lora_tp_grad_norm import (
    _FakeFSDP,
    _clip_grad_norm,
    _install_test_model_parallel_group,
)


def _gloo_all_gather_into_tensor(output, input_, group=None, async_op=False):
    # gloo has no all_gather_into_tensor; same [W, *shape] semantics as NCCL.
    del async_op
    parts = list(output.unbind(0))
    dist.all_gather(parts, input_.contiguous(), group=group)


def _worker(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
    )
    try:
        _install_test_model_parallel_group(dist.group.WORLD, world_size)
        os.environ["MOVA_LORA_GROUPED_BACKEND"] = "padded"
        dist.all_gather_into_tensor = _gloo_all_gather_into_tensor

        from xllm.lora_sharded import (
            SharedLoRAGroupRowParallelLinear,
            ShardedLoRAGroupRowParallelLinear,
        )
        from xllm.modules.model_parallel.layers import GroupRowParallelLinear
        from xllm.parameter_layout import is_tensor_parallel_replicated

        fsdp_groups = [dist.new_group([r]) for r in range(world_size)]
        local_in = 8 // world_size
        for cls in (SharedLoRAGroupRowParallelLinear, ShardedLoRAGroupRowParallelLinear):
            for zero_b in (True, False):
                torch.manual_seed(0)
                base = GroupRowParallelLinear(
                    8,
                    8,
                    num_groups=2,
                    backend="sequential",
                    input_is_parallel=True,
                    parallel_output=True,
                ).float()
                base.weight.requires_grad_(False)
                module = cls(base, rank=2, alpha=2.0, dropout=0.0)
                assert is_tensor_parallel_replicated(module.lora_b)
                assert not is_tensor_parallel_replicated(module.lora_a)
                # The frozen base output does not affect LoRA grads, and gloo
                # lacks the base layer's reduce-scatter.
                base.forward = lambda inp, _gs: torch.zeros(
                    inp.shape[0], 8 // world_size
                )
                with torch.no_grad():
                    torch.manual_seed(7)
                    module.lora_b.copy_(torch.randn_like(module.lora_b))
                    if zero_b:
                        module.lora_b.zero_()
                torch.manual_seed(123)
                full_input = torch.randn(5, 8)
                local_input = full_input[
                    :, rank * local_in:(rank + 1) * local_in
                ].contiguous()
                out = module(local_input, [3, 2])
                torch.manual_seed(99)
                upstream = torch.randn(5, 8)
                (out * upstream[:, rank * local_in:(rank + 1) * local_in]).sum().backward()

                # lora_b grads are identical on every TP rank.
                gathered = [
                    torch.zeros_like(module.lora_b.grad) for _ in range(world_size)
                ]
                dist.all_gather(gathered, module.lora_b.grad.contiguous())
                for grad in gathered:
                    torch.testing.assert_close(grad, gathered[0])

                # True norm: A is TP-sharded (sum over ranks), B counted once.
                a_power = module.lora_a.grad.pow(2).sum()
                dist.all_reduce(a_power)
                true_norm = math.sqrt(
                    a_power.item() + module.lora_b.grad.pow(2).sum().item()
                )
                fake = _FakeFSDP(
                    [module.lora_a, module.lora_b],
                    fsdp_group=fsdp_groups[rank],
                    tp_group=dist.group.WORLD,
                    tp_world_size=world_size,
                )
                reported = _clip_grad_norm(fake, max_norm=1e9)
                assert math.isclose(reported, true_norm, rel_tol=1e-5), (
                    cls.__name__,
                    zero_b,
                    reported,
                    true_norm,
                )
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_grouped_value_lora_b_counted_once_in_tp_grad_norm():
    world_size = 2
    fd, rendezvous = tempfile.mkstemp(prefix="xllm-value-lora-tp-norm-")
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


if __name__ == "__main__":
    test_grouped_value_lora_b_counted_once_in_tp_grad_norm()
