"""Two-GPU smoke for router KL tensor-parallel values and detached clean rows.

Run on an allocated GPU node with:
    torchrun --standalone --nproc-per-node=2 tests/test_mova_router_kl_tp.py
"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import xllm.modules.moe.router as routing


def main():
    dist.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    world = dist.get_world_size()
    assert world == 2
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    routing.get_model_parallel_world_size = lambda: world
    routing.get_model_parallel_group = lambda: dist.group.WORLD

    torch.manual_seed(2718)
    full_x = torch.randn(1, 6, 8, device=device)
    full_weight = torch.randn(7, 8, device=device) / 3
    x = full_x[:, :, rank * 4:(rank + 1) * 4].contiguous().requires_grad_(True)
    weight = full_weight[:, rank * 4:(rank + 1) * 4].contiguous().requires_grad_(True)
    noisy = torch.tensor([1, 2], device=device)
    clean = torch.tensor([4, 5], device=device)

    for score_func in ("sigmoid", "softmax"):
        x.grad = None
        weight.grad = None
        selected, indices, _, kl = routing.topk_routing(
            x, weight, 7, 2, score_func, None, None, None, None,
            noisy, clean, 0.5,
        )
        baseline, baseline_ids, _, baseline_aux = routing.topk_routing(
            x, weight, 7, 2, score_func, None, None, None, None,
        )
        assert baseline_aux is None
        torch.testing.assert_close(selected, baseline, rtol=0, atol=0)
        assert torch.equal(indices, baseline_ids)
        gathered = [torch.empty_like(indices) for _ in range(world)]
        dist.all_gather(gathered, indices)
        assert all(torch.equal(indices, other) for other in gathered)

        full_x_reference = full_x.detach().clone().requires_grad_(True)
        full_weight_reference = full_weight.detach().clone().requires_grad_(True)
        full_logits = F.linear(full_x_reference, full_weight_reference)
        full_scores = full_logits.sigmoid() if score_func == "sigmoid" else full_logits.softmax(-1)
        reference = F.kl_div(
            (full_scores[:, noisy] / 0.5).log_softmax(-1).reshape(-1, 7),
            (full_scores[:, clean] / 0.5).softmax(-1).reshape(-1, 7).detach(),
            reduction="batchmean",
        )
        torch.testing.assert_close(kl, reference, rtol=1e-5, atol=1e-6)
        kl.backward()
        reference.backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(weight.grad).all()
        torch.testing.assert_close(x.grad[:, clean], torch.zeros_like(x.grad[:, clean]), rtol=0, atol=0)
        assert x.grad[:, noisy].abs().sum() > 0
        torch.testing.assert_close(
            x.grad, full_x_reference.grad[:, :, rank * 4:(rank + 1) * 4],
            rtol=1e-4, atol=1e-6,
        )
        torch.testing.assert_close(
            weight.grad, full_weight_reference.grad[:, rank * 4:(rank + 1) * 4],
            rtol=1e-4, atol=1e-6,
        )
    if rank == 0:
        print("TP2 router KL value, routing parity, detached clean rows: PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
