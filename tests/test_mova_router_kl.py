"""The router KL must match its dense reference without changing sparse routing."""

import pytest
import torch
import torch.nn.functional as F

import xllm.modules.moe.router as routing


@pytest.fixture(autouse=True)
def single_model_parallel_rank(monkeypatch):
    monkeypatch.setattr(routing, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(routing, "get_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(routing, "get_model_parallel_group", lambda: None)


@pytest.mark.parametrize("score_func", ["sigmoid", "softmax"])
def test_router_kl_value_and_gradient_match_dense_reference(score_func):
    torch.manual_seed(17)
    router = routing.TopKRouter(
        6, 5, 2, bias=True, bias_update_rate=0.001, score_func=score_func,
    )
    router.bias_update_rate = 0.0
    router.weight.requires_grad_(False)
    router.bias.copy_(torch.tensor([0.08, -0.02, 0.03, 0.0, -0.01]))
    x = torch.randn(1, 6, 6, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    noisy = torch.tensor([1, 2, 3], dtype=torch.long)
    clean = torch.tensor([4, 5, 5], dtype=torch.long)
    temperature = 0.25

    with routing.use_router_kl_context(routing.RouterKLContext(noisy, clean, temperature)):
        selected, indices, _, kl = router(x)
    with routing.use_router_kl_context(None):
        original_selected, original_indices, _, original_aux = router(x.detach())
    assert original_aux is None
    torch.testing.assert_close(selected, original_selected, rtol=0, atol=0)
    assert torch.equal(indices, original_indices)

    logits = F.linear(reference_x, router.weight)
    base_scores = torch.sigmoid(logits) if score_func == "sigmoid" else logits.softmax(-1)
    selection_scores = base_scores + router.bias
    teacher = (selection_scores[:, clean] / temperature).softmax(-1).reshape(-1, router.num_experts).detach()
    draft_log = (selection_scores[:, noisy] / temperature).log_softmax(-1).reshape(-1, router.num_experts)
    reference_kl = F.kl_div(draft_log, teacher, reduction="batchmean")
    torch.testing.assert_close(kl, reference_kl, rtol=1e-6, atol=1e-6)

    kl.backward()
    reference_kl.backward()
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=1e-5, atol=1e-6)


def test_identical_paired_scores_have_zero_kl_and_gradient():
    torch.manual_seed(19)
    router = routing.TopKRouter(4, 4, 2, bias=False)
    x = torch.randn(1, 2, 4, requires_grad=True)
    positions = torch.tensor([0, 1], dtype=torch.long)
    with routing.use_router_kl_context(routing.RouterKLContext(positions, positions, 1.0)):
        _, _, _, kl = router(x)
    assert abs(kl.item()) < 1e-7
    kl.backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x.grad), rtol=0, atol=1e-8)
