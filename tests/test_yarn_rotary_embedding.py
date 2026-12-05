import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.modeling_rope_utils import _compute_yarn_parameters


_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "xllm"
    / "modules"
    / "rotary_positional_embedding.py"
)
_SPEC = importlib.util.spec_from_file_location("xllm_rotary_for_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
RotaryEmbedding = _MODULE.RotaryEmbedding


def test_default_rope_preserves_legacy_frequencies():
    embedding = RotaryEmbedding(embed_dim=64, max_positions=32, base=500000)
    actual = embedding._precompute_freqs(torch.device("cpu"))
    expected = 1.0 / (
        500000
        ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert embedding.attention_factor == 1.0


def test_xllm1b_yarn_matches_transformers_reference():
    rope_scaling = {
        "rope_type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 8192,
        "attention_factor": 1.2772588722239782,
        "beta_fast": 128.0,
        "beta_slow": 4.0,
        "truncate": True,
    }
    reference_config = SimpleNamespace(
        rope_theta=1000000.0,
        rope_scaling=rope_scaling,
        head_dim=64,
        hidden_size=1536,
        num_attention_heads=32,
        max_position_embeddings=131072,
    )
    expected_inv_freq, expected_attention_factor = _compute_yarn_parameters(
        reference_config, torch.device("cpu")
    )

    embedding = RotaryEmbedding(
        embed_dim=64,
        max_positions=16384,
        base=1000000.0,
        rope_type="yarn",
        scaling_factor=16.0,
        original_max_position_embeddings=8192,
        attention_factor=1.2772588722239782,
        beta_fast=128.0,
        beta_slow=4.0,
        truncate=True,
    )
    actual_inv_freq = embedding._precompute_freqs(torch.device("cpu"))
    torch.testing.assert_close(actual_inv_freq, expected_inv_freq, rtol=0, atol=0)
    assert embedding.attention_factor == expected_attention_factor

    positions = torch.tensor([0, 1, 8191, 8192, 16383], dtype=torch.float32)
    expected_angles = torch.outer(positions, expected_inv_freq)
    expected = torch.polar(
        torch.full_like(expected_angles, expected_attention_factor), expected_angles
    )
    actual = embedding.get_freqs_cis(0, 16384, torch.device("cpu")).index_select(
        0, positions.long()
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
