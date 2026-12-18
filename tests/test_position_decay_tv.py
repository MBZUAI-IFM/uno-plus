import math

import pytest
import torch

from xllm.training import dense


def test_position_decay_weights_match_reference():
    pos = torch.arange(8)
    w = dense._position_decay_weights(pos, 8)
    ref = torch.tensor([math.exp(-j / 7) for j in range(8)])
    assert torch.allclose(w, ref)
    assert w[0] == 1.0 and w[-1] == pytest.approx(math.exp(-1.0))


def test_position_decay_weighted_mean_normalization():
    # Weighted TV = sum(w_j * tv_j) / sum(w_j); equal per-row TV must give the same value as uniform.
    pos = torch.tensor([0, 1, 2, 7, 0, 3])
    tv = torch.full((6,), 0.25)
    w = dense._position_decay_weights(pos, 8)
    assert torch.allclose((w * tv).sum() / w.sum(), tv.mean())


def test_config_accepts_position_decay():
    assert dense._normalize_tv_loss_type("position-decay") == "position_decay"
    cfg = dense.BBQXLLMBlockDiffConf(block_size=8, block_size_choices="8", tv_loss_type="position_decay")
    assert cfg.tv_loss_type == "position_decay"
    with pytest.raises(ValueError):
        dense.BBQXLLMBlockDiffConf(block_size=8, block_size_choices="8", tv_loss_type="exp2")
