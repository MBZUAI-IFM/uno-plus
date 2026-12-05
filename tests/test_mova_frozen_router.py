"""Frozen teachers must freeze routing buffers as well as parameters."""
import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import xllm.modules.moe.router as routing
from trainers.mova.train_mova_xllm_lora_sharded import freeze_teacher_router_bias


@pytest.fixture
def router(monkeypatch):
    monkeypatch.setattr(routing, 'get_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(routing, 'get_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(routing, 'get_model_parallel_group', lambda: None)
    monkeypatch.setattr(routing, 'get_hybrid_shard_data_parallel_world_size', lambda: 1)
    monkeypatch.setattr(routing, 'get_hybrid_shard_data_parallel_group', lambda: None)
    torch.manual_seed(41)
    layer = routing.TopKRouter(8, 4, 2, bias=True, bias_update_rate=0.001)
    layer.weight.requires_grad_(False)
    layer.bias.copy_(torch.tensor([1.0, 0.5, 0.0, -1.0]))
    return layer


@pytest.mark.parametrize('recompute', [False, True])
def test_bias_is_preserved_but_input_gradient_flows(router, monkeypatch, recompute):
    reference = copy.deepcopy(router)
    before = router.bias.clone()
    assert freeze_teacher_router_bias(nn.Sequential(router)) == 1
    x = torch.randn(2, 5, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    coeff = torch.randn(2, 5, 2)
    actual_scores, actual_indices, _, _ = router(x)
    ref_scores, ref_indices, _, _ = reference(ref_x)
    torch.testing.assert_close(actual_scores, ref_scores, rtol=0, atol=0)
    assert torch.equal(actual_indices, ref_indices)
    (ref_scores * coeff).sum().backward()
    assert not torch.equal(reference.bias, before)

    def reject_bias_communication():
        raise AssertionError('Frozen bias must not do a bias-balancing all-reduce')
    monkeypatch.setattr(routing, 'get_hybrid_shard_data_parallel_group', reject_bias_communication)
    if recompute:
        actual_scores = checkpoint(lambda value: router(value)[0], x, use_reentrant=False)
    (actual_scores * coeff).sum().backward()
    assert torch.equal(router.bias, before)
    torch.testing.assert_close(x.grad, ref_x.grad)
    assert x.grad.abs().sum() > 0
    assert router.weight.grad is None


def test_reject_trainable_router_in_frozen_teacher(router):
    router.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='frozen router weights'):
        freeze_teacher_router_bias(router)


def test_freeze_is_idempotent_and_preserves_checkpoint_bias(router):
    before = router.state_dict()['bias'].clone()
    assert freeze_teacher_router_bias(router) == 1
    assert freeze_teacher_router_bias(router) == 1
    assert router.bias_update_rate == 0.0
    assert torch.equal(router.state_dict()['bias'], before)
