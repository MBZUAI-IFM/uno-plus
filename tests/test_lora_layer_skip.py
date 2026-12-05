import pytest
import torch.nn as nn

from xllm.config import ModelConf, parse_layer_id_ranges
from xllm.models.transformer import _freeze_skipped_lora_layer


def test_empty_lora_skip_layer_ids_keeps_default_path():
    cfg = ModelConf(lora_rank=128)
    assert cfg.lora_skip_layer_ids == ""
    assert parse_layer_id_ranges(cfg.lora_skip_layer_ids, cfg.num_layers) == []


def test_parse_lora_skip_layer_ids_supports_ranges_and_commas():
    assert parse_layer_id_ranges("0,2,12-15,23", 36) == [
        0,
        2,
        12,
        13,
        14,
        15,
        23,
    ]


def test_parse_lora_skip_layer_ids_rejects_invalid_ranges():
    with pytest.raises(ValueError):
        parse_layer_id_ranges("12-10", 36)
    with pytest.raises(ValueError):
        parse_layer_id_ranges("36", 36)
    with pytest.raises(ValueError):
        parse_layer_id_ranges("1,,2", 36)


def test_model_conf_validates_lora_skip_layer_ids_when_lora_is_enabled():
    cfg = ModelConf(num_layers=36, lora_rank=128, lora_skip_layer_ids="12-23")
    assert parse_layer_id_ranges(cfg.lora_skip_layer_ids, cfg.num_layers) == list(
        range(12, 24)
    )

    with pytest.raises(ValueError):
        ModelConf(num_layers=36, lora_rank=128, lora_skip_layer_ids="12-99")


def test_model_conf_ignores_lora_skip_layer_ids_when_lora_is_disabled():
    cfg = ModelConf(num_layers=36, lora_rank=0, lora_skip_layer_ids="12-99")
    assert cfg.lora_rank == 0


def test_skipped_lora_layer_freezes_base_weights():
    layer = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 4))
    _freeze_skipped_lora_layer(layer, train_bias="none")
    assert not any(param.requires_grad for param in layer.parameters())


def test_skipped_lora_layer_respects_train_bias_all():
    layer = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 4))
    _freeze_skipped_lora_layer(layer, train_bias="all")
    for name, param in layer.named_parameters():
        assert param.requires_grad == name.endswith(".bias")
