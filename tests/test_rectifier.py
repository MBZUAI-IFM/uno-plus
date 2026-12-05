import pytest
import torch

from xllm.modules.rectifier import AcceptRatePredictor, RectifierHead


def test_rectifier_head_shapes_and_seed_reproducibility():
    previous_ids = torch.tensor([1, 2, 3])
    hidden = torch.randn(3, 5)
    first = RectifierHead(vocab_size=11, hidden_size=5, rank=4, seed=123)
    second = RectifierHead(vocab_size=11, hidden_size=5, rank=4, seed=123)

    torch.testing.assert_close(first(previous_ids=previous_ids, hidden_states=hidden), second(hidden, previous_ids))
    assert first.previous_features(previous_ids).shape == (3, 4)
    assert first(hidden, previous_ids).shape == (3, 11)


def test_gated_rectifier_and_confidence_head_shapes():
    previous_ids = torch.tensor([1, 2])
    hidden = torch.randn(2, 6)
    rectifier = RectifierHead(vocab_size=13, hidden_size=6, rank=3, head_type="gated")
    confidence = AcceptRatePredictor(input_dim=9)

    correction = rectifier(hidden, previous_ids)
    features = torch.cat([hidden, rectifier.previous_features(previous_ids).to(hidden.dtype)], dim=-1)
    confidence_logits = confidence(features)

    assert correction.shape == (2, 13)
    assert confidence_logits.shape == (2,)


def test_rectifier_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        RectifierHead(vocab_size=11, hidden_size=5, rank=0)
    with pytest.raises(ValueError):
        RectifierHead(vocab_size=11, hidden_size=5, head_type="unknown")
