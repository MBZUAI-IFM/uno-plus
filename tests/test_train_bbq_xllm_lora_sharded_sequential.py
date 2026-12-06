from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import xllm.training.dense as trainer


class _TinyOutput(nn.Module):
    def forward(self, hidden, targets=None, token_mask=None, return_normalized_hidden=False):
        del targets, token_mask
        logits = torch.cat([hidden, -hidden], dim=-1)
        if return_normalized_hidden:
            return logits, hidden
        return logits


class _TinyConfidenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, features):
        return features[..., 0] * self.weight


class _TinyRectifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.01))

    def forward(self, normalized_hidden, previous_ids):
        del previous_ids
        correction = normalized_hidden[..., :1] * self.weight
        return torch.cat([correction, -correction], dim=-1)


class _TinyModel(nn.Module):
    context_parallel_size = 1
    context_parallel_rank = 0
    chunk_size = 1

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.output = _TinyOutput()

    def forward(self, tokens, return_hidden_states=False, **kwargs):
        del kwargs
        hidden = tokens.float().unsqueeze(-1) * self.scale
        assert return_hidden_states
        return hidden, None, None


def _patch_trainer_for_tiny_model(monkeypatch):
    monkeypatch.setattr(trainer, "get_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        trainer,
        "build_rank_local_block_diff_mask",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        trainer,
        "gather_copy_context_parallel_region",
        lambda hidden, dim: hidden,
    )

    def differentiable_l1(source_logits, target_logits, fp32=True):
        del target_logits, fp32
        return torch.sigmoid(source_logits[:, 0])

    monkeypatch.setattr(
        trainer,
        "vocab_parallel_total_variation_detached_target",
        differentiable_l1,
    )
    monkeypatch.setattr(
        trainer,
        "vocab_parallel_cross_entropy",
        lambda logits, targets, ignore_index: logits[..., 0] * 0.0,
    )


def _cfg(
    *,
    tv_loss_type=None,
    confidence_head_alpha=0.0,
    kl_teacher_base_model=False,
):
    blockdiff_values = dict(
        block_size=4,
        previous_block_size=0,
        noise="masking",
        mask_token_id=7,
        sparse_block_mask=False,
        kl_teacher_base_model=kl_teacher_base_model,
        selective_logits_chunk_size=2,
        forward_kl_weight=0.0,
        backward_kl_weight=0.0,
        tv_loss_weight=1.0,
        kl_position_weight_gamma=0.0,
        checkpoint_kl_loss=False,
        kl_top_k=0,
        kl_fp32=True,
        ce_target="label",
        alpha_balance_kl="active",
        loss_auto_balance=False,
        ce_alpha=0.0,
        ce_alpha_scale=1.0,
    )
    if tv_loss_type is not None:
        blockdiff_values["tv_loss_type"] = tv_loss_type

    return SimpleNamespace(
        seed=0,
        data_parallel_rank=0,
        context_parallel_size=1,
        context_parallel_rank=0,
        moe_router_load_balancing_type=None,
        deterministic=True,
        dtype="float32",
        model=SimpleNamespace(
            confidence_head_alpha=confidence_head_alpha,
            confidence_head_with_rectifier=False,
            confidence_head_detach_features=True,
        ),
        blockdiff=SimpleNamespace(**blockdiff_values),
    )


@pytest.mark.parametrize("tv_loss_type", [None, "uniform"])
def test_sharded_trainer_preserves_uniform_default(
    monkeypatch,
    tv_loss_type,
):
    _patch_trainer_for_tiny_model(monkeypatch)
    cfg = _cfg(tv_loss_type=tv_loss_type)
    model = _TinyModel()
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 22, 23]])
    y = torch.tensor([[-100, -100, 20, 21, 22, 23]])

    loss, metrics = trainer.compute_block_diffusion_loss(
        cfg,
        model,
        tokenizer,
        x,
        y,
    )
    loss.backward()

    per_token_l1 = torch.sigmoid(torch.tensor(0.7))
    torch.testing.assert_close(loss.detach(), per_token_l1)
    torch.testing.assert_close(metrics["tv_loss"], per_token_l1)
    removed_metrics = {
        "uniform_tv_loss",
        "sequential_overlap_loss",
        "sequential_prefix_sum",
        "sequential_prefix_blocks",
        "tv_loss_weight",
        "alpha",
        "scaled_alpha",
        "alpha_kl_loss",
        "alpha_balance_loss",
        "clean_ce_loss",
        "combined_loss",
        "kl_teacher_base_model",
        "kl_top_k",
        "ce_target_teacher_argmax",
        "ce_uses_diffusion_logits",
    }
    assert removed_metrics.isdisjoint(metrics)
    assert model.scale.grad is not None
    assert model.scale.grad.abs() > 0


def test_sharded_trainer_rejects_sequential_prefix(monkeypatch):
    _patch_trainer_for_tiny_model(monkeypatch)
    cfg = _cfg(tv_loss_type="sequential_prefix")
    model = _TinyModel()
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 22, 23]])
    y = torch.tensor([[-100, -100, 20, 21, 22, 23]])

    with pytest.raises(ValueError, match="tv_loss_type"):
        trainer.compute_block_diffusion_loss(cfg, model, tokenizer, x, y)


def test_confidence_loss_uses_detached_tv_acceptance_target(monkeypatch):
    _patch_trainer_for_tiny_model(monkeypatch)
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 22, 23]])
    y = torch.tensor([[-100, -100, 20, 21, 22, 23]])

    baseline = _TinyModel()
    base_loss, _ = trainer.compute_block_diffusion_loss(
        _cfg(),
        baseline,
        tokenizer,
        x,
        y,
    )
    base_loss.backward()

    with_confidence = _TinyModel()
    with_confidence.confidence_head = _TinyConfidenceHead()
    loss, metrics = trainer.compute_block_diffusion_loss(
        _cfg(confidence_head_alpha=0.5),
        with_confidence,
        tokenizer,
        x,
        y,
    )
    loss.backward()

    per_token_l1 = torch.sigmoid(torch.tensor(0.7))
    confidence_target = (1.0 - 0.5 * per_token_l1).clamp(0.0, 1.0)
    confidence_logit = torch.tensor(0.7 * 0.25)
    expected_confidence = F.binary_cross_entropy_with_logits(
        confidence_logit,
        confidence_target,
    )

    torch.testing.assert_close(metrics["tv_loss"], per_token_l1)
    torch.testing.assert_close(metrics["confidence_loss"], expected_confidence)
    torch.testing.assert_close(loss.detach(), per_token_l1 + 0.5 * expected_confidence)
    torch.testing.assert_close(with_confidence.scale.grad, baseline.scale.grad)
    assert with_confidence.confidence_head.weight.grad is not None
    assert with_confidence.confidence_head.weight.grad.abs() > 0


def test_rectifier_requires_base_teacher(monkeypatch):
    _patch_trainer_for_tiny_model(monkeypatch)
    cfg = _cfg()
    model = _TinyModel()
    model.rectifier = _TinyRectifier()
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 22, 23]])
    y = torch.tensor([[-100, -100, 20, 21, 22, 23]])

    with pytest.raises(ValueError, match="kl_teacher_base_model"):
        trainer.compute_block_diffusion_loss(cfg, model, tokenizer, x, y)


def test_rectifier_allows_tail_answer(monkeypatch):
    _patch_trainer_for_tiny_model(monkeypatch)
    cfg = _cfg(kl_teacher_base_model=True)
    model = _TinyModel()
    model.rectifier = _TinyRectifier()
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 22, 23]])
    y = torch.tensor([[-100, -100, 20, 21, 22, 23]])

    loss, metrics = trainer.compute_block_diffusion_loss(cfg, model, tokenizer, x, y)
    loss.backward()

    assert metrics["tv_loss"] > 0
    assert model.rectifier.weight.grad is not None
    assert model.rectifier.weight.grad.abs() > 0


def test_rectifier_allows_non_tail_answer(monkeypatch):
    # The multi-span layout supervises any labelled span, not only a tail answer.
    _patch_trainer_for_tiny_model(monkeypatch)
    cfg = _cfg(kl_teacher_base_model=True)
    model = _TinyModel()
    model.rectifier = _TinyRectifier()
    tokenizer = SimpleNamespace(vocab_size=100)
    x = torch.tensor([[10, 11, 20, 21, 30, 31]])
    y = torch.tensor([[-100, -100, 20, 21, -100, -100]])

    loss, metrics = trainer.compute_block_diffusion_loss(cfg, model, tokenizer, x, y)
    loss.backward()

    assert metrics["tv_loss"] > 0
    assert model.rectifier.weight.grad is not None
    assert model.rectifier.weight.grad.abs() > 0
