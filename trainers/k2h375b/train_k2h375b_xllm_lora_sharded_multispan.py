"""Multi-span block-diffusion LoRA trainer for K2-Horizon-375B-A23B (native xLLM).

This is the MoVA multi-span trainer (``trainers/mova/train_mova_xllm_lora_sharded_multispan.py``
on top of ``trainers/mova/train_mova_xllm_lora_sharded.py``) applied to the plain
K2 MoE ``k2moe-375B-a23B``: the same ``[noisy | clean]`` full-sequence layout,
hybrid Flash/Flex block-diffusion attention, frozen-base clean teacher, uniform
noise TV objective, staged block-size curriculum, LoRA-only checkpoints and
resume logic. Nothing in the loss or the step differs; what differs is the model:

* no MoVA value experts (``model.num_values == 0``), so the sparse layers are
  ``TransformerMoEBlock`` (standard GQA attention + 192-expert MoE) and the
  value-expert LoRA modes do not apply; ``wv`` gets an ordinary LoRA;
* partial RoPE (64 of 128 head dims, theta 1e7), no attention gate;
* routed experts are partitioned over the TP group, so TP=8 (one node) keeps
  the expert all-to-all on NVLink. The base checkpoint must be converted with
  ``tools/convert_hf_k2h375b_to_xllm.py --tp-size <model_parallel_size>``.

Before anything is built, ``check_k2h375b_config`` compares the resolved model
config with the ``config.json`` the converter wrote next to the base weights,
so a wrong preset override (e.g. the preset's rope_base 5e5 instead of the
checkpoint's 1e7) fails at startup instead of silently training a mismatched
model.

Launch with ``examples/k2h-375b/train.sh``.
"""

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Direct script execution: make ``trainers`` importable from the checkout root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from trainers.mova import train_mova_xllm_lora_sharded_multispan as multispan  # noqa: E402

base = multispan.base

# (base config.json "model" key, ModelConf attribute) pairs that must agree.
_MATCHED_FIELDS = (
    ("model_dim", "model_dim"),
    ("num_layers", "num_layers"),
    ("num_dense_layers", "num_dense_layers"),
    ("num_heads", "num_heads"),
    ("num_kv_heads", "num_kv_heads"),
    ("head_dim", "head_dim"),
    ("rope_head_dim", "rope_head_dim"),
    ("rope_base", "rope_base"),
    ("ffn_hidden_dim", "ffn_hidden_dim"),
    ("expert_inter_dim", "expert_inter_dim"),
    ("num_experts", "num_experts"),
    ("num_activated_experts", "num_activated_experts"),
    ("num_shared_experts", "num_shared_experts"),
    ("num_values", "num_values"),
    ("moe_router_score_func", "moe_router_score_func"),
    ("moe_router_bias", "moe_router_bias"),
    ("moe_router_scaling_factor", "moe_router_scaling_factor"),
    ("layernorm_num_groups", "layernorm_num_groups"),
    ("norm_eps", "norm_eps"),
    ("apply_attn_gate", "apply_attn_gate"),
    ("qknorm", "qknorm"),
)


def _resolved(model_cfg, attr):
    value = getattr(model_cfg, attr)
    if attr == "head_dim" and value is None:
        return model_cfg.model_dim // model_cfg.num_heads
    if attr == "rope_head_dim" and value is None:
        return _resolved(model_cfg, "head_dim")
    return value


def _same(expected, actual) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) == bool(actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    return expected == actual


def check_k2h375b_config(cfg) -> None:
    """Refuse configurations that do not match the converted K2-Horizon base."""
    model = cfg.model
    tp = int(cfg.model_parallel_size)
    errors = []
    if model.num_values != 0:
        errors.append(f"model.num_values={model.num_values}; K2-Horizon-375B has no MoVA value experts")
    if model.num_experts <= 0:
        errors.append("model.num_experts must be > 0 (expected the k2moe-375B-a23B preset)")
    for name in ("num_experts", "num_kv_heads", "num_heads"):
        if getattr(model, name) % tp:
            errors.append(f"model.{name}={getattr(model, name)} is not divisible by model_parallel_size={tp}")
    if not cfg.base_model_dir:
        errors.append("base_model_dir is required (the frozen base is the clean teacher)")
    else:
        config_path = Path(cfg.base_model_dir) / "config.json"
        if not config_path.is_file():
            errors.append(f"{config_path} is missing; convert with tools/convert_hf_k2h375b_to_xllm.py")
        else:
            converted = json.loads(config_path.read_text())
            base_tp = converted.get("model_parallel_size")
            if base_tp != tp:
                errors.append(
                    f"base checkpoint was converted for model_parallel_size={base_tp}, "
                    f"run uses {tp}; reconvert with --tp-size {tp}"
                )
            expected_model = converted.get("model", {})
            for key, attr in _MATCHED_FIELDS:
                if key not in expected_model:
                    continue
                if not _same(expected_model[key], _resolved(model, attr)):
                    errors.append(
                        f"model.{attr}={_resolved(model, attr)!r} but the base checkpoint has "
                        f"{key}={expected_model[key]!r}"
                    )
    if errors:
        raise ValueError("K2-Horizon-375B config check failed:\n  " + "\n  ".join(errors))
    base.logger.info(
        "K2-Horizon-375B config check passed against %s (TP=%d).",
        Path(cfg.base_model_dir) / "config.json", tp,
    )


def main() -> None:
    base.REQUIRE_MOVA_VALUES = False
    base.MODEL_CONFIG_CHECK = check_k2h375b_config
    multispan.main()


if __name__ == "__main__":
    main()
