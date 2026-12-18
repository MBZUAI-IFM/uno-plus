"""Block-diffusion LoRA trainer for the dense K2-Horizon bases, on the native xLLM sharded-LoRA path.

Every batch uses the full-sequence multi-span layout:

    [noisy full sequence | clean full sequence]

``labels != -100`` is the single source of truth for assistant target tokens.
Only those tokens are corrupted, paired for KL/TV, selected for shifted CE,
and routed through LoRA on the noisy branch.  Non-target system/user/tool
tokens remain clean in both copies.  Disjoint target spans are supported.

The block-diffusion attention rule is applied with ``prompt_len=0`` and
``answer_len=valid_input_len``.  Each row is duplicated before batch-level
padding, so a short row stays short while a full configured 16K row produces
an internal forward sequence of up to 32K tokens.  The clean branch is always
the frozen base model (``blockdiff.kl_teacher_base_model`` is forced on).

The command-line entry point is ``train_dense.py`` at the repository root.
"""

import math
from typing import List, Dict, Any, Tuple, Optional
from timeit import default_timer as timer
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
import gc
import os
import json
import pickle
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed.checkpoint as dist_ckpt
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from xllm.config import (
    TokenizerConf,
    SlurmConf,
    ModelConf,
    OptimConf,
    TrainerConf,
    ValidConf,
    DiffusionConf,
    SingleJSONLIteratorConfig,
    MultiJSONLIteratorConfig,
    ArrowIteratorConfig,
    RolloutJSONLIteratorConfig,
    MultiRolloutJSONLIteratorConfig,
)
from xllm.checkpointing import (
    checkpoint_keep_periods,
    get_latest_checkpoint_paths_for_sharded_states,
    get_base_model_checkpoint_path,
    get_last_restart_step,
    make_checkpointer,
)
from xllm.data.iterator.base import DataIterator
from xllm.data.iterator.build import build_training_iterator
from xllm.data.tokenizer import build_tokenizer
from xllm.distributed import (
    init_signal_handler,
    init_torch_distributed,
    initialize_model_parallel,
    get_data_parallel_group,
    get_hybrid_shard_data_parallel_group,
    get_model_parallel_group,
    get_model_parallel_world_size,
)
from xllm.distributed.utils import reduce_scalar
from xllm.train_step_guards import NonFiniteGradGuard, count_real_tokens
from xllm.distributed.slurm import get_global_rank
from xllm.logger import initialize_logger, add_logger_file_handler
from xllm.cluster_check import check_cluster
from xllm.utils import (
    mkdir,
    setup_env,
    log_host,
    clip_grad_norm_,
    log_restart_infos,
    set_random_seed,
    num_parameters,
    check_random_for_sync,
    check_batch_for_sync,
    get_model_state,
    get_sharded_optimizer_state,
    get_torch_dtype,
    set_model_state,
    set_sharded_optimizer_state,
    check_local_optimizer_state_layout,
    reshard_optimizer_state,
    get_master_rank_in_replicated_group,
)
from xllm.models import build_model
from xllm.models.transformer import Transformer
import xllm.models.transformer as xllm_transformer
from xllm.modules.context_parallel import (
    gather_from_context_parallel_region,
    gather_copy_context_parallel_region,
)
from xllm.lora_sharded import apply_lora as apply_sharded_lora
from xllm.lora_sharded import disable_lora
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.model_parallel import (
    vocab_parallel_cross_entropy,
    vocab_parallel_total_variation as _vocab_parallel_total_variation,
)
from xllm.optim import build_optimizer, rescale_grads
from xllm.monitor import GPUMonitor, Timings, LossTracker
from xllm.metrics import MetricLogger, build_mlogger
from xllm.configuration import Config, cfg_from_cli
try:
    import wandb
    has_wandb = True
except:
    has_wandb = False

logger = getLogger()

IGNORE_INDEX = -100
FLEX_TILE = 128

# Keep the production trainer and xllm.lora implementation untouched. This
# copied entrypoint opts the Transformer constructor into the experimental
# A-column/B-row LoRA implementation before build_model instantiates it.
xllm_transformer.apply_lora = apply_sharded_lora


@dataclass
class BBQXLLMBlockDiffConf(Config):
    """Block-diffusion options that are consumed by this native xLLM BBQ trainer."""

    enabled: bool = False
    block_size: int = 8
    block_size_choices: str = ""
    block_size_choice_seed: int = 42
    block_size_schedule: str = "balanced"
    reset_optimizer_each_stage: bool = False
    previous_block_size: int = 0
    ce_alpha: float = 0.0
    loss_auto_balance: bool = False
    ce_alpha_scale: float = 1.0
    tv_loss_weight: float = 1.0
    tv_loss_type: str = "uniform"
    ce_target: str = "label"
    alpha_balance_kl: str = "active"
    forward_kl_weight: float = 0.0
    backward_kl_weight: float = 0.0
    kl_position_weight_gamma: float = 0.0
    kl_fp32: bool = True
    kl_top_k: int = 0
    selective_logits_chunk_size: int = 2048
    checkpoint_kl_loss: bool = True
    kl_teacher_base_model: bool = False
    sparse_block_mask: bool = True
    noise: str = "uniform"
    noise_iteration_offset: int = 0
    mask_token_id: int = 151669

    def __post_init__(self):
        assert self.block_size > 0
        block_sizes = parse_block_size_choices(self.block_size_choices)
        minimum_block_size = min(block_sizes) if block_sizes else self.block_size
        assert 0 <= self.previous_block_size < minimum_block_size
        assert self.block_size_schedule in ("balanced", "staged")
        assert self.ce_target == "label"
        assert self.alpha_balance_kl in ("active", "forward", "backward", "sum")
        assert self.forward_kl_weight >= 0.0
        assert self.backward_kl_weight >= 0.0
        assert self.tv_loss_weight >= 0.0
        tv_loss_type = _normalize_tv_loss_type(self.tv_loss_type)
        if tv_loss_type not in ("uniform", "position_decay"):
            raise ValueError(
                "The dense trainer supports "
                "blockdiff.tv_loss_type=uniform or position_decay"
            )
        if tv_loss_type == "position_decay" and min(block_sizes or (self.block_size,)) < 2:
            raise ValueError("blockdiff.tv_loss_type=position_decay requires block sizes >= 2")
        assert self.kl_top_k >= 0
        assert self.noise in ("uniform", "masking")
        assert self.noise_iteration_offset >= 0


def parse_block_size_choices(raw_choices: str) -> Tuple[int, ...]:
    """Parse a comma-separated mixed-block schedule and reject duplicates."""
    raw_choices = str(raw_choices).strip()
    if not raw_choices:
        return ()
    choices = tuple(int(value.strip()) for value in raw_choices.split(","))
    if any(value <= 0 for value in choices):
        raise ValueError(f"block_size_choices must be positive, got {choices}")
    if len(set(choices)) != len(choices):
        raise ValueError(f"block_size_choices must be unique, got {choices}")
    return choices


def select_training_block_size(
    bd_cfg,
    optimizer_step: int,
    *,
    total_steps: Optional[int] = None,
) -> int:
    """Choose one block size per optimizer step, identically on every rank.

    Each consecutive group covers every configured size exactly once, while a
    dedicated stateless RNG shuffles the order.  Gradient-accumulation
    microbatches therefore share one attention/noise block size.
    """
    choices = parse_block_size_choices(bd_cfg.block_size_choices)
    if not choices:
        return int(bd_cfg.block_size)
    schedule = str(getattr(bd_cfg, "block_size_schedule", "balanced"))
    if schedule == "staged":
        if total_steps is None or int(total_steps) <= 0:
            raise ValueError("staged block-size scheduling requires positive total_steps")
        stage = min(
            int(optimizer_step) * len(choices) // int(total_steps),
            len(choices) - 1,
        )
        return choices[stage]
    if schedule != "balanced":
        raise ValueError(f"unsupported block_size_schedule: {schedule!r}")
    cycle, offset = divmod(int(optimizer_step), len(choices))
    shuffled = list(choices)
    random.Random(int(bd_cfg.block_size_choice_seed) + cycle).shuffle(shuffled)
    return shuffled[offset]


def staged_phase_start_steps(bd_cfg, total_steps: int) -> Tuple[int, ...]:
    """Return zero-based optimizer steps where later staged phases begin."""
    choices = parse_block_size_choices(bd_cfg.block_size_choices)
    if not choices or len(choices) == 1:
        return ()
    if str(getattr(bd_cfg, "block_size_schedule", "balanced")) != "staged":
        raise ValueError("phase-wise optimizer reset requires staged block-size scheduling")
    total_steps = int(total_steps)
    if total_steps <= 0:
        raise ValueError("phase-wise optimizer reset requires positive total_steps")
    num_phases = len(choices)
    return tuple(
        (phase * total_steps + num_phases - 1) // num_phases
        for phase in range(1, num_phases)
    )


def scheduler_step_for_global_step(
    global_step: int,
    phase_start_steps: Tuple[int, ...] = (),
) -> int:
    """Map a global optimizer step to the current scheduler's local step.

    A staged phase reset happens at the beginning of the next training-loop
    iteration.  Therefore a checkpoint written exactly on a phase boundary
    still contains the previous phase's scheduler state.  Only boundaries
    strictly before the checkpoint step contribute to the scheduler offset.
    """
    global_step = int(global_step)
    if global_step < 0:
        raise ValueError(f"global_step must be non-negative, got {global_step}")
    previous_phase_start = max(
        (int(step) for step in phase_start_steps if int(step) < global_step),
        default=0,
    )
    return global_step - previous_phase_start


@dataclass
class BBQXLLMTrainerConf(TrainerConf):
    """Trainer schema with only the block-diffusion options supported by this entrypoint."""

    blockdiff: BBQXLLMBlockDiffConf
    data_position_checkpoint_dir: str = ""
    checkpoint_steps: str = ""


def parse_checkpoint_steps(raw_steps: str, total_steps: int) -> Tuple[int, ...]:
    """Parse and validate an explicit optimizer-step checkpoint schedule."""
    raw_steps = str(raw_steps).strip()
    if not raw_steps:
        return ()
    steps = tuple(int(value.strip()) for value in raw_steps.split(","))
    if any(step <= 0 or step > int(total_steps) for step in steps):
        raise ValueError(
            f"checkpoint_steps must be within [1, {total_steps}], got {steps}"
        )
    if tuple(sorted(set(steps))) != steps:
        raise ValueError(
            f"checkpoint_steps must be unique and strictly increasing, got {steps}"
        )
    return steps


def _saved_blockdiff(saved_cfg: dict) -> dict:
    """The block-diffusion group of a config.json a training run wrote.

    Checkpoints written before the rename store it under "idlm". Never fall
    back to an empty dict: the caller reads noise_iteration_offset out of this,
    and a silent 0 would restart the noise schedule instead of continuing it.
    """

    for key in ("blockdiff", "idlm"):
        if key in saved_cfg:
            return saved_cfg[key]
    raise KeyError(
        "saved config.json has neither a 'blockdiff' nor an 'idlm' section; "
        f"top-level keys are {sorted(saved_cfg)}"
    )


def _rewrite_legacy_cli_args() -> None:
    """Accept pre-rename CLI spellings, and drop options that became no-ops.

    The block-diffusion config group used to be called ``idlm``, so batch
    scripts written before the rename pass ``--idlm.*``. Map them onto
    ``--blockdiff.*`` rather than failing on an unrecognized argument.
    """

    for index, arg in enumerate(sys.argv[1:], start=1):
        if arg.startswith("--idlm."):
            sys.argv[index] = "--blockdiff." + arg[len("--idlm."):]
            logger.warning(
                "--idlm.* is the old name for --blockdiff.*; rewrote %s", arg
            )

    deprecated = {"--blockdiff.kl_loss_scale"}
    filtered = [sys.argv[0]]
    index = 1
    while index < len(sys.argv):
        arg = sys.argv[index]
        option = arg.split("=", 1)[0]
        if option not in deprecated:
            filtered.append(arg)
            index += 1
            continue
        logger.warning("Ignoring removed no-op option %s", option)
        index += 1
        if "=" not in arg and index < len(sys.argv):
            index += 1
    sys.argv[:] = filtered


def _checkpoint_state_dict_keys(checkpoint_id: Path) -> Optional[set[str]]:
    metadata_path = Path(checkpoint_id) / ".metadata"
    if not metadata_path.exists():
        return None
    try:
        with metadata_path.open("rb") as f:
            metadata = pickle.load(f)
    except Exception as exc:
        logger.warning("Could not read checkpoint metadata from %s: %s", metadata_path, exc)
        return None
    state_dict_metadata = getattr(metadata, "state_dict_metadata", None)
    if state_dict_metadata is None:
        return None
    return set(state_dict_metadata.keys())


def restore_data_position_only(cfg: BBQXLLMTrainerConf, data_iterator: DataIterator) -> Optional[int]:
    """Restore only the next Arrow row from a checkpoint, leaving training state fresh."""

    checkpoint_value = cfg.data_position_checkpoint_dir
    if not checkpoint_value:
        return None
    if cfg.iter_type != "arrow":
        raise ValueError("data_position_checkpoint_dir currently supports only iter_type=arrow")
    if not hasattr(data_iterator, "set_position_after_consumed"):
        raise TypeError("Arrow data iterator does not support next-row checkpoint restoration")

    checkpoint_dir = Path(checkpoint_value).resolve()
    if checkpoint_dir.name == "training_state":
        checkpoint_dir = checkpoint_dir.parent
    state_path = checkpoint_dir / "training_state" / f"training_state.{cfg.slurm.global_rank:05d}.pth"
    if not state_path.is_file():
        raise FileNotFoundError(
            f"Missing exact-rank training state for data-only resume: {state_path}"
        )

    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint config: {config_path}")
    with config_path.open() as f:
        source_cfg = json.load(f)

    source_world_size = int(source_cfg["slurm"]["world_size"])
    source_mp_size = int(source_cfg["model_parallel_size"])
    source_cp_size = int(source_cfg["context_parallel_size"])
    source_dp_size = source_world_size // (source_mp_size * source_cp_size)
    current_world_size = int(cfg.slurm.world_size)
    current_mp_size = int(cfg.model_parallel_size)
    current_cp_size = int(cfg.context_parallel_size)
    current_dp_size = current_world_size // (current_mp_size * current_cp_size)
    if (source_mp_size, source_cp_size, source_dp_size) != (
        current_mp_size,
        current_cp_size,
        current_dp_size,
    ):
        raise ValueError(
            "Data-only resume requires identical MP/CP/DP topology; "
            f"source={source_mp_size}/{source_cp_size}/{source_dp_size}, "
            f"current={current_mp_size}/{current_cp_size}/{current_dp_size}"
        )

    source_arrow = source_cfg.get("iter_arrow", {})
    source_data_dir = Path(source_arrow.get("data_dir", "")).resolve()
    current_data_dir = Path(cfg.iter_arrow.data_dir).resolve()
    source_shuffle = bool(source_arrow.get("shuffle_shards", False))
    source_shuffle_seed = int(source_arrow.get("shuffle_seed", 0))
    if (
        source_data_dir != current_data_dir
        or source_shuffle != bool(cfg.iter_arrow.shuffle_shards)
        or source_shuffle_seed != int(cfg.iter_arrow.shuffle_seed)
    ):
        raise ValueError(
            "Data-only resume requires identical Arrow data path and shard ordering; "
            f"source=({source_data_dir}, {source_shuffle}, {source_shuffle_seed}), "
            f"current=({current_data_dir}, {cfg.iter_arrow.shuffle_shards}, "
            f"{cfg.iter_arrow.shuffle_seed})"
        )

    state_dict = torch.load(state_path, map_location="cpu", weights_only=False)
    source_step = int(state_dict["step"])
    source_grad_accum = int(source_cfg["gradient_accumulation_steps"])
    source_noise_offset = int(_saved_blockdiff(source_cfg).get("noise_iteration_offset", 0))
    expected_noise_offset = source_noise_offset + source_step * source_grad_accum
    if int(cfg.blockdiff.noise_iteration_offset) != expected_noise_offset:
        raise ValueError(
            "noise_iteration_offset must continue immediately after the source checkpoint; "
            f"expected {expected_noise_offset} (= {source_noise_offset} + "
            f"{source_step} * {source_grad_accum}), "
            f"got {cfg.blockdiff.noise_iteration_offset}"
        )

    saved_position = state_dict["file_position"]
    resumed_position = data_iterator.set_position_after_consumed(saved_position)
    logger.info(
        "Restored data position only from %s: source_step=%d saved_position=%s "
        "next_position=%s noise_iteration_offset=%d; optimizer, scheduler, and local step remain fresh.",
        state_path,
        source_step,
        saved_position,
        resumed_position,
        cfg.blockdiff.noise_iteration_offset,
    )
    return source_step


def _base_checkpoint_load_state_for_lora(model_state_dict: Dict[str, Any], checkpoint_id: Path) -> Dict[str, Any]:
    if not any(".base_layer." in key for key in model_state_dict):
        return model_state_dict
    checkpoint_keys = _checkpoint_state_dict_keys(checkpoint_id)
    if checkpoint_keys is not None and any(".base_layer." in key or ".lora_" in key for key in checkpoint_keys):
        logger.info("Loading LoRA checkpoint into LoRA model without base-key aliasing.")
        return model_state_dict

    load_state_dict = {}
    aliased_base_keys = 0
    skipped_lora_keys = 0
    for key, value in model_state_dict.items():
        if (
            ".lora_" in key
            or ".lora_dropout" in key
            or key.startswith("rectifier.")
            or key.startswith("confidence_head.")
        ):
            skipped_lora_keys += 1
            continue
        load_key = key.replace(".base_layer.", ".")
        if load_key != key:
            aliased_base_keys += 1
        load_state_dict[load_key] = value

    logger.info(
        "Loading base checkpoint into LoRA model with %d aliased base keys and %d fresh LoRA keys.",
        aliased_base_keys,
        skipped_lora_keys,
    )
    return load_state_dict


def _checkpoint_load_state_with_fresh_missing(
    model_state_dict: Dict[str, Any],
    checkpoint_id: Path,
    *,
    fresh_prefixes: Tuple[str, ...],
) -> Dict[str, Any]:
    checkpoint_keys = _checkpoint_state_dict_keys(checkpoint_id)
    if checkpoint_keys is None:
        return model_state_dict

    fresh_missing = [
        key for key in model_state_dict
        if key.startswith(fresh_prefixes) and key not in checkpoint_keys
    ]
    if not fresh_missing:
        return model_state_dict

    logger.warning(
        "Checkpoint %s is missing %d newly-added trainable keys (%s); "
        "leaving them freshly initialized.",
        checkpoint_id,
        len(fresh_missing),
        ", ".join(sorted(fresh_missing)[:8]),
    )
    return {
        key: value for key, value in model_state_dict.items()
        if key in checkpoint_keys
    }


def _detach_metric(value, device=None):
    if torch.is_tensor(value):
        return value.detach()
    if device is None:
        return float(value)
    return torch.tensor(float(value), device=device)


def _mean_metric(values):
    first = values[0]
    if torch.is_tensor(first):
        return torch.stack([v.float() for v in values]).mean().item()
    return float(np.mean(values))


def _normalize_tv_loss_type(raw_loss_type) -> str:
    loss_type = str(raw_loss_type or "uniform").strip().lower().replace("-", "_")
    if loss_type in ("uniform", "l1", "tv"):
        return "uniform"
    return loss_type


def _position_decay_weights(block_positions, block_size):
    """TV row weight exp(-j / (B - 1)) for block position j (B = 8 gives exp(-j / 7))."""
    return torch.exp(-block_positions.float() / float(int(block_size) - 1))


def _acceptance_proxy_accumulators(per_token_l1, block_positions, block_size):
    """Return per-position overlap sums/counts from exact probability L1."""
    block_size = int(block_size)
    if per_token_l1.ndim != 1 or block_positions.ndim != 1:
        raise ValueError("Acceptance-proxy inputs must be one-dimensional")
    if per_token_l1.shape != block_positions.shape:
        raise ValueError(
            "Acceptance-proxy L1 values and positions must have the same shape, "
            f"got {tuple(per_token_l1.shape)} and {tuple(block_positions.shape)}"
        )

    positions = block_positions.to(device=per_token_l1.device, dtype=torch.long)
    # The existing TV implementation returns L1(p, q), not 0.5 * L1(p, q).
    # The maximal-coupling acceptance probability is sum_v min(p_v, q_v).
    proxy = (1.0 - 0.5 * per_token_l1.detach().float()).clamp_(0.0, 1.0)
    sums = torch.zeros(block_size, device=proxy.device, dtype=torch.float32)
    counts = torch.zeros_like(sums)
    sums.scatter_add_(0, positions, proxy)
    counts.scatter_add_(0, positions, torch.ones_like(proxy))
    metrics = {}
    for pos in range(block_size):
        metrics[f"_accept_proxy_sum_pos_{pos}"] = sums[pos]
        metrics[f"_accept_proxy_count_pos_{pos}"] = counts[pos]
    return metrics


def _finalize_acceptance_proxy_metrics(metrics, block_size, previous_block_size):
    """Replace private sum/count fields with user-facing position means."""
    position_means = []
    for pos in range(int(block_size)):
        sum_key = f"_accept_proxy_sum_pos_{pos}"
        count_key = f"_accept_proxy_count_pos_{pos}"
        if sum_key not in metrics and count_key not in metrics:
            continue
        if sum_key not in metrics or count_key not in metrics:
            raise KeyError(f"Incomplete acceptance-proxy accumulators for position {pos}")
        proxy_sum = float(metrics.pop(sum_key))
        proxy_count = float(metrics.pop(count_key))
        if proxy_count > 0.0:
            value = proxy_sum / proxy_count
            metrics[f"accept_proxy_pos_{pos}"] = value
            if pos < int(previous_block_size):
                position_means.append(value)
    if position_means:
        metrics["accept_proxy_old_mean"] = sum(position_means) / len(position_means)
    return metrics


def _rectifier_previous_features(rectifier, previous_ids):
    if hasattr(rectifier, "previous_features"):
        return rectifier.previous_features(previous_ids)
    module = getattr(rectifier, "module", None)
    if module is not None and hasattr(module, "previous_features"):
        return module.previous_features(previous_ids)
    module = getattr(rectifier, "_fsdp_wrapped_module", None)
    if module is not None and hasattr(module, "previous_features"):
        return module.previous_features(previous_ids)
    if hasattr(rectifier, "markov_w1"):
        return rectifier.markov_w1(previous_ids.long())
    raise AttributeError("Unable to access rectifier previous-token features")


def _validate_bbq_loss_config(bd_cfg, model_cfg=None) -> Tuple[float, float]:
    tv_loss_type = _normalize_tv_loss_type(getattr(bd_cfg, "tv_loss_type", "uniform"))
    tv_loss_weight = float(getattr(bd_cfg, "tv_loss_weight", 0.0))
    confidence_head_alpha = (
        0.0
        if model_cfg is None
        else float(getattr(model_cfg, "confidence_head_alpha", 0.0))
    )
    unsupported = []
    if tv_loss_weight <= 0.0:
        unsupported.append(f"blockdiff.tv_loss_weight={tv_loss_weight}")
    if tv_loss_type not in ("uniform", "position_decay"):
        unsupported.append(f"blockdiff.tv_loss_type={tv_loss_type!r}")
    if confidence_head_alpha < 0.0:
        unsupported.append(f"model.confidence_head_alpha={confidence_head_alpha}")
    if float(getattr(bd_cfg, "forward_kl_weight", 0.0)) != 0.0:
        unsupported.append(
            f"blockdiff.forward_kl_weight={float(getattr(bd_cfg, 'forward_kl_weight'))}"
        )
    if float(getattr(bd_cfg, "backward_kl_weight", 0.0)) != 0.0:
        unsupported.append(
            f"blockdiff.backward_kl_weight={float(getattr(bd_cfg, 'backward_kl_weight'))}"
        )
    if bool(getattr(bd_cfg, "loss_auto_balance", False)):
        unsupported.append("blockdiff.loss_auto_balance=true")
    if float(getattr(bd_cfg, "ce_alpha", 0.0)) != 0.0:
        unsupported.append(f"blockdiff.ce_alpha={float(getattr(bd_cfg, 'ce_alpha'))}")
    if float(getattr(bd_cfg, "ce_alpha_scale", 1.0)) != 1.0:
        unsupported.append(
            f"blockdiff.ce_alpha_scale={float(getattr(bd_cfg, 'ce_alpha_scale'))}"
        )
    if str(getattr(bd_cfg, "ce_target", "label")) != "label":
        unsupported.append(f"blockdiff.ce_target={getattr(bd_cfg, 'ce_target')!r}")
    if str(getattr(bd_cfg, "alpha_balance_kl", "active")) != "active":
        unsupported.append(
            f"blockdiff.alpha_balance_kl={getattr(bd_cfg, 'alpha_balance_kl')!r}"
        )
    if float(getattr(bd_cfg, "kl_position_weight_gamma", 0.0)) != 0.0:
        unsupported.append(
            "blockdiff.kl_position_weight_gamma="
            f"{float(getattr(bd_cfg, 'kl_position_weight_gamma'))}"
        )
    if int(getattr(bd_cfg, "kl_top_k", 0) or 0) != 0:
        unsupported.append(f"blockdiff.kl_top_k={int(getattr(bd_cfg, 'kl_top_k'))}")
    if unsupported:
        raise ValueError(
            "This sharded LoRA BBQ trainer is specialized to the TV/L1 "
            "+ optional confidence objective; unsupported settings: "
            + ", ".join(unsupported)
        )
    return tv_loss_weight, confidence_head_alpha


def patch_xllm_transformer_for_external_attention():
    """Allow this trainer to pass an external dense attention mask to xllm Transformer."""
    if getattr(Transformer.forward, "_bbq_external_attention", False):
        return

    original_forward = Transformer.forward

    def forward_with_external_attention(
        self,
        tokens,
        multi_segments,
        targets=None,
        token_mask=None,
        moe_router_load_balancing_type=None,
        deterministic=True,
        cache=None,
        gather_all_context_losses=True,
        discard_kv_length=0,
        attention_mask=None,
        position_ids=None,
        block_mask=None,
        return_hidden_states=False,
        lora_mask=None,
    ):
        if attention_mask is None:
            return original_forward(
                self,
                tokens=tokens,
                multi_segments=multi_segments,
                targets=targets,
                token_mask=token_mask,
                moe_router_load_balancing_type=moe_router_load_balancing_type,
                deterministic=deterministic,
                cache=cache,
                gather_all_context_losses=gather_all_context_losses,
                discard_kv_length=discard_kv_length,
                position_ids=position_ids,
                block_mask=block_mask,
                return_hidden_states=return_hidden_states,
                lora_mask=lora_mask,
            )

        if block_mask is not None:
            raise ValueError("Pass either attention_mask or block_mask, not both.")
        if lora_mask is not None:
            raise NotImplementedError("External BBQ dense attention path does not support lora_mask.")
        if self.context_parallel_size != 1:
            raise NotImplementedError("External BBQ attention mask requires context_parallel_size=1 for now.")
        if self.efficient_attn is not None:
            raise NotImplementedError("External BBQ attention mask requires model.efficient_attn=None for now.")
        if multi_segments:
            raise NotImplementedError("External BBQ attention mask is mutually exclusive with multi_segments.")
        assert cache is None, "training model does not support kv cache."

        bsz, seq_len = tokens.shape
        is_flex_mask = isinstance(attention_mask, BlockMask)
        if not is_flex_mask:
            assert attention_mask.shape == (bsz, seq_len, seq_len), attention_mask.shape
        if position_ids is not None:
            if position_ids.shape != tokens.shape:
                raise ValueError(f"position_ids shape {position_ids.shape} != tokens shape {tokens.shape}")
            if bsz > 1 and not torch.equal(position_ids, position_ids[:1].expand_as(position_ids)):
                raise NotImplementedError(
                    "External BBQ xllm path supports position_ids only when all local rows share the same positions. "
                    "Use per-rank batch_size=1 or group equal-length samples."
                )

        emb = self.embed(tokens)
        if self.emb_scale is not None:
            emb = emb * self.emb_scale

        x = memory_efficient_dropout(emb, self.dropout, self.training)
        if self.rope is None:
            freq_cis = None
        elif position_ids is None:
            freq_cis = self.rope.get_freqs_cis(0, seq_len, x.device)
        else:
            pos = position_ids[0].to(device=x.device, dtype=torch.long)
            freqs = self.rope.get_freqs_cis(0, int(pos.max().item()) + 1, x.device)
            freq_cis = freqs.index_select(0, pos)
        attn_mask = attention_mask if is_flex_mask else attention_mask.type_as(x)

        aux_loss_sum = None
        for i, layer in enumerate(self.layers):
            if self.layerwise_ckpt:
                x, aux_loss, _ = checkpoint(
                    layer, x, freq_cis, attn_mask, None,
                    moe_router_load_balancing_type, deterministic,
                    None, use_reentrant=False, preserve_rng_state=True
                )
            else:
                x, aux_loss, _ = layer(
                    x, freq_cis, attn_mask, None,
                    moe_router_load_balancing_type, deterministic,
                    None, discard_kv_length=discard_kv_length
                )
            if aux_loss is not None:
                aux_loss_sum = aux_loss if aux_loss_sum is None else aux_loss_sum + aux_loss

        if return_hidden_states:
            return x, aux_loss_sum, None

        if self.layerwise_ckpt:
            logits_or_loss = checkpoint(
                self.output, x, targets, token_mask, use_reentrant=False, preserve_rng_state=True
            )
        else:
            logits_or_loss = self.output(x, targets, token_mask)

        if targets is not None and gather_all_context_losses:
            logits_or_loss = gather_from_context_parallel_region(logits_or_loss)

        return logits_or_loss, aux_loss_sum, None

    forward_with_external_attention._bbq_external_attention = True
    Transformer.forward = forward_with_external_attention


def _gather_flat_rows(x, flat_indices, row_width: int):
    batch_idx = torch.div(flat_indices, row_width, rounding_mode="floor")
    seq_pos = torch.remainder(flat_indices, row_width)
    return x[batch_idx, seq_pos, :]


def _get_output_layer(model):
    return model.module.output if hasattr(model, "module") else model.output


def _project_rows(output_layer, hidden_rows):
    if hidden_rows.numel() == 0:
        raise ValueError("_project_rows cannot infer vocab shard size from an empty hidden_rows tensor")
    return output_layer(hidden_rows.unsqueeze(0), None).squeeze(0)


def _data_parallel_max_count(local_count: int, device: torch.device) -> int:
    """Return the maximum row count across the FSDP/data-parallel group."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return int(local_count)
    count = torch.tensor(int(local_count), dtype=torch.long, device=device)
    torch.distributed.all_reduce(
        count,
        op=torch.distributed.ReduceOp.MAX,
        group=get_data_parallel_group(),
    )
    return int(count.item())


def _pad_hidden_rows(hidden_rows: torch.Tensor, target_rows: int) -> torch.Tensor:
    """Pad selected hidden rows so every FSDP rank projects the same shape."""
    target_rows = int(target_rows)
    current_rows = int(hidden_rows.shape[0])
    if current_rows > target_rows:
        raise ValueError(f"Cannot pad {current_rows} hidden rows to smaller size {target_rows}")
    if current_rows == target_rows:
        return hidden_rows
    padding = hidden_rows.new_zeros((target_rows - current_rows, *hidden_rows.shape[1:]))
    return torch.cat((hidden_rows, padding), dim=0)


def _maybe_checkpoint(function, *args, enabled: bool):
    if not enabled:
        return function(*args)
    return checkpoint(function, *args, use_reentrant=False)


def _maybe_cast_logits(cfg, logits):
    if cfg.blockdiff.kl_fp32:
        return logits
    loss_dtype = get_torch_dtype(cfg.dtype)
    if loss_dtype is not None and logits.is_floating_point() and logits.dtype != loss_dtype:
        return logits.to(dtype=loss_dtype)
    return logits


def round_up_to_multiple(length: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((int(length) + multiple - 1) // multiple) * multiple


def bbq_pad_multiple(
    context_parallel_size: int = 1,
    chunk_size: int = 0,
    *,
    flex_tile: int = FLEX_TILE,
) -> int:
    if context_parallel_size <= 0:
        raise ValueError(f"context_parallel_size must be positive, got {context_parallel_size}")
    if flex_tile <= 0:
        raise ValueError(f"flex_tile must be positive, got {flex_tile}")
    if chunk_size < 0:
        raise ValueError(f"chunk_size must be non-negative, got {chunk_size}")
    if chunk_size == 0:
        return int(flex_tile)
    return math.lcm(int(flex_tile), int(context_parallel_size) * int(chunk_size))


def q_xt_full(
    answer,
    bd_cfg,
    vocab_size,
    *,
    noise_generator: Optional[torch.Generator] = None,
    model_parallel_group=None,
):
    """Corrupt every answer token for the full-noise BBQ objective."""
    answer_len = int(answer.shape[0])
    clean_mask = torch.zeros(answer_len, dtype=torch.bool, device=answer.device)
    if answer_len == 0:
        return answer.clone(), clean_mask
    if bd_cfg.noise == "masking":
        noisy = torch.full_like(answer, bd_cfg.mask_token_id)
    elif bd_cfg.noise == "uniform":
        is_mp_leader = (
            model_parallel_group is None
            or torch.distributed.get_rank(group=model_parallel_group) == 0
        )
        if is_mp_leader:
            noisy = torch.randint(
                0,
                vocab_size,
                (answer_len,),
                device=answer.device,
                dtype=answer.dtype,
                generator=noise_generator,
            )
        else:
            noisy = torch.empty_like(answer)

        if model_parallel_group is not None:
            leader_global_rank = torch.distributed.get_global_rank(model_parallel_group, 0)
            torch.distributed.broadcast(
                noisy,
                src=leader_global_rank,
                group=model_parallel_group,
            )
    else:
        raise ValueError(f"Unknown block-diffusion noise type: {bd_cfg.noise!r}")
    return noisy, clean_mask


def _valid_sequence_lengths_from_padding(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return valid lengths and whether negative padding is a trailing suffix."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [B, L], got {x.shape}")
    valid_lengths = []
    trailing_padding_ok = []
    for row in x:
        invalid_input = row < 0
        invalid_positions = invalid_input.nonzero(as_tuple=False).flatten()
        if invalid_positions.numel() == 0:
            valid_length = int(row.shape[0])
            trailing_ok = True
        else:
            valid_length = int(invalid_positions[0].item())
            trailing_ok = bool(torch.all(invalid_input[valid_length:]).item())
        valid_lengths.append(valid_length)
        trailing_padding_ok.append(trailing_ok)
    return (
        torch.tensor(valid_lengths, dtype=torch.long, device=x.device),
        torch.tensor(trailing_padding_ok, dtype=torch.bool, device=x.device),
    )


def _count_target_spans(target_mask: torch.Tensor) -> torch.Tensor:
    """Count contiguous True runs independently for every batch row."""
    if target_mask.ndim != 2:
        raise ValueError(f"target_mask must have shape [B, L], got {target_mask.shape}")
    previous = torch.zeros_like(target_mask)
    previous[:, 1:] = target_mask[:, :-1]
    return (target_mask & ~previous).sum(dim=1)


def build_full_sequence_multispan_batch(
    x,
    y,
    bd_cfg,
    vocab_size,
    *,
    pad_multiple: Optional[int] = None,
    noise_generator: Optional[torch.Generator] = None,
    model_parallel_group=None,
):
    """Build ``[noisy full sequence | clean full sequence]`` BBQ inputs.

    ``y != IGNORE_INDEX`` may contain any number of disjoint spans.  The input
    sequence is duplicated in full so that the existing attention rule can
    operate on one continuous timeline.  Padding and non-target context remain
    clean and do not contribute to KL/TV/CE.
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError(f"x and y must have identical [B, L] shapes, got {x.shape} and {y.shape}")

    batch_size, sequence_len = x.shape
    device = x.device
    pad_multiple = FLEX_TILE if pad_multiple is None else int(pad_multiple)
    if pad_multiple <= 0:
        raise ValueError(f"pad_multiple must be positive, got {pad_multiple}")

    target_mask = y != IGNORE_INDEX
    span_counts = _count_target_spans(target_mask)

    valid_lengths = []
    for batch_idx in range(batch_size):
        invalid_input = x[batch_idx] < 0
        if torch.any(invalid_input & target_mask[batch_idx]):
            raise ValueError("A supervised target token has a negative input id")
        invalid_positions = invalid_input.nonzero(as_tuple=False).flatten()
        if invalid_positions.numel() == 0:
            valid_length = sequence_len
        else:
            valid_length = int(invalid_positions[0].item())
            if not torch.all(invalid_input[valid_length:]):
                raise ValueError("Negative padding token ids must form one trailing suffix")
        if valid_length <= 0:
            raise ValueError("Every multispan row must contain at least one valid input token")
        valid_lengths.append(valid_length)

    total_len = round_up_to_multiple(2 * max(valid_lengths), pad_multiple)
    concat_ids = x.new_zeros((batch_size, total_len))
    position_ids = x.new_zeros((batch_size, total_len))
    lora_mask = torch.zeros((batch_size, total_len), dtype=torch.bool, device=device)

    kl_noisy_flat = []
    kl_clean_flat = []
    kl_answer_pos = []
    ce_noisy_flat = []
    ce_clean_flat = []
    ce_targets = []

    for batch_idx in range(batch_size):
        valid_length = valid_lengths[batch_idx]
        row_target_mask = target_mask[batch_idx, :valid_length]
        clean_row = x[batch_idx, :valid_length].clone()
        noisy_row = clean_row.clone()
        target_tokens = clean_row[row_target_mask]
        noisy_targets, _ = q_xt_full(
            target_tokens,
            bd_cfg,
            vocab_size,
            noise_generator=noise_generator,
            model_parallel_group=model_parallel_group,
        )
        noisy_row[row_target_mask] = noisy_targets

        clean_start = valid_length
        row_end = 2 * valid_length
        positions = torch.arange(valid_length, device=device, dtype=x.dtype)
        concat_ids[batch_idx, :valid_length] = noisy_row
        concat_ids[batch_idx, clean_start:row_end] = clean_row
        position_ids[batch_idx, :valid_length] = positions
        position_ids[batch_idx, clean_start:row_end] = positions
        lora_mask[batch_idx, :valid_length] = row_target_mask

        base_offset = batch_idx * total_len
        for token_pos_tensor in row_target_mask.nonzero(as_tuple=False).flatten():
            token_pos = int(token_pos_tensor.item())
            noisy_pos = base_offset + token_pos
            clean_pos = base_offset + clean_start + token_pos
            kl_noisy_flat.append(noisy_pos)
            kl_clean_flat.append(clean_pos)
            # Keep block positions aligned with the unchanged full-sequence
            # attention rule, whose blocks start at original position zero.
            kl_answer_pos.append(token_pos)
            ce_noisy_flat.append(noisy_pos)
            ce_clean_flat.append(clean_pos)
            target = (
                int(y[batch_idx, token_pos + 1].item())
                if token_pos + 1 < valid_length
                else IGNORE_INDEX
            )
            ce_targets.append(target)

    to_long = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    return {
        "concat_ids": concat_ids,
        "position_ids": position_ids,
        "lora_mask": lora_mask,
        "prompt_lens": torch.zeros(batch_size, dtype=torch.long, device=device),
        "answer_lens": to_long(valid_lengths),
        "valid_sequence_lengths": to_long(valid_lengths),
        "total_len": total_len,
        "kl_noisy_flat": to_long(kl_noisy_flat),
        "kl_clean_flat": to_long(kl_clean_flat),
        "kl_answer_pos": to_long(kl_answer_pos),
        "ce_noisy_flat": to_long(ce_noisy_flat),
        "ce_clean_flat": to_long(ce_clean_flat),
        "ce_targets": to_long(ce_targets),
        "target_mask": target_mask,
        "target_span_counts": span_counts,
        "bbq_layout": "full_sequence_multispan",
    }


def _validate_rectifier_teacher_layout(packed, kl_teacher_base_model: bool):
    if not kl_teacher_base_model:
        raise ValueError("Rectifier requires kl_teacher_base_model=true")
    if "valid_sequence_lengths" not in packed:
        raise ValueError("Rectifier requires valid sequence lengths for the teacher branch")


def build_dense_block_diff_mask(prompt_lens, answer_lens, block_size, total_len, device):
    """Build an additive dense attention mask for the BBQ layout."""
    bsz = prompt_lens.shape[0]
    q_idx = torch.arange(total_len, device=device).view(1, total_len, 1)
    kv_idx = torch.arange(total_len, device=device).view(1, 1, total_len)
    prompt_lens = prompt_lens.view(bsz, 1, 1)
    answer_lens = answer_lens.view(bsz, 1, 1)

    n0 = prompt_lens
    n1 = prompt_lens + answer_lens
    n2 = prompt_lens + 2 * answer_lens

    q_prompt = q_idx < n0
    q_noisy = (q_idx >= n0) & (q_idx < n1)
    q_clean = (q_idx >= n1) & (q_idx < n2)
    q_pad = q_idx >= n2

    kv_prompt = kv_idx < n0
    kv_noisy = (kv_idx >= n0) & (kv_idx < n1)
    kv_clean = (kv_idx >= n1) & (kv_idx < n2)

    aq = q_idx - n0
    aqc = q_idx - n1
    ak = kv_idx - n0
    akc = kv_idx - n1

    prompt_rule = kv_prompt & (kv_idx <= q_idx)
    clean_rule = kv_prompt | (kv_clean & (akc <= aqc))
    noisy_rule = (
        kv_prompt
        | (kv_clean & ((akc // block_size) < (aq // block_size)))
        | (kv_noisy & ((ak // block_size) == (aq // block_size)) & (ak <= aq))
    )
    pad_rule = kv_idx == q_idx
    allowed = (
        (q_prompt & prompt_rule)
        | (q_noisy & noisy_rule)
        | (q_clean & clean_rule)
        | (q_pad & pad_rule)
    )

    mask = torch.full((bsz, total_len, total_len), float("-inf"), device=device)
    return mask.masked_fill(allowed, 0.0)


def build_flex_block_diff_mask(prompt_lens, answer_lens, block_size, total_len, device):
    """Build a FlexAttention BlockMask for the BBQ layout without materializing LxL tensors."""
    prompt_lens = prompt_lens.to(device=device)
    answer_lens = answer_lens.to(device=device)

    def mask_mod(b, h, q_idx, kv_idx):
        del h
        n0 = prompt_lens[b]
        n1 = n0 + answer_lens[b]
        n2 = n0 + 2 * answer_lens[b]

        q_prompt = q_idx < n0
        q_noisy = (q_idx >= n0) & (q_idx < n1)
        q_clean = (q_idx >= n1) & (q_idx < n2)
        q_pad = q_idx >= n2

        kv_prompt = kv_idx < n0
        kv_noisy = (kv_idx >= n0) & (kv_idx < n1)
        kv_clean = (kv_idx >= n1) & (kv_idx < n2)

        aq = q_idx - n0
        aqc = q_idx - n1
        ak = kv_idx - n0
        akc = kv_idx - n1

        prompt_rule = kv_prompt & (kv_idx <= q_idx)
        clean_rule = kv_prompt | (kv_clean & (akc <= aqc))
        noisy_rule = (
            kv_prompt
            | (kv_clean & ((akc // block_size) < (aq // block_size)))
            | (kv_noisy & ((ak // block_size) == (aq // block_size)) & (ak <= aq))
        )
        pad_rule = kv_idx == q_idx
        return (
            (q_prompt & prompt_rule)
            | (q_noisy & noisy_rule)
            | (q_clean & clean_rule)
            | (q_pad & pad_rule)
        )

    flex_block_size = int(os.environ.get("BBQ_FLEX_BLOCK_SIZE", "128"))
    q_block_size = flex_block_size
    kv_block_size = flex_block_size
    num_q_blocks = (int(total_len) + q_block_size - 1) // q_block_size
    num_kv_blocks = (int(total_len) + kv_block_size - 1) // kv_block_size
    bsz = int(prompt_lens.shape[0])

    kv_num_blocks = torch.zeros((bsz, 1, num_q_blocks), dtype=torch.int32)
    kv_indices = torch.zeros((bsz, 1, num_q_blocks, num_kv_blocks), dtype=torch.int32)

    prompt_lens_cpu = prompt_lens.detach().to("cpu", dtype=torch.long).tolist()
    answer_lens_cpu = answer_lens.detach().to("cpu", dtype=torch.long).tolist()

    def block_floor(pos, tile_size):
        return pos // tile_size

    def block_ceil(pos, tile_size):
        return (pos + tile_size - 1) // tile_size

    def add_token_interval(blocks, start, end):
        start = max(0, int(start))
        end = min(int(total_len), int(end))
        if end <= start:
            return
        first = block_floor(start, kv_block_size)
        last = block_ceil(end, kv_block_size)
        blocks.update(range(first, last))

    for b, (prompt_len, answer_len) in enumerate(zip(prompt_lens_cpu, answer_lens_cpu)):
        n0 = int(prompt_len)
        n1 = n0 + int(answer_len)
        n2 = n0 + 2 * int(answer_len)
        for q_block in range(num_q_blocks):
            q_start = q_block * q_block_size
            q_end = min(q_start + q_block_size, int(total_len))
            blocks = set()

            prompt_q_end = min(q_end, n0)
            if q_start < prompt_q_end:
                add_token_interval(blocks, 0, prompt_q_end)

            noisy_q_start = max(q_start, n0)
            noisy_q_end = min(q_end, n1)
            if noisy_q_start < noisy_q_end:
                add_token_interval(blocks, 0, n0)

                noisy_answer_lo = noisy_q_start - n0
                noisy_answer_hi = noisy_q_end - 1 - n0
                first_answer_block = noisy_answer_lo // block_size
                last_answer_block = noisy_answer_hi // block_size
                add_token_interval(
                    blocks,
                    n0 + first_answer_block * block_size,
                    min(n1, n0 + (last_answer_block + 1) * block_size),
                )
                add_token_interval(
                    blocks,
                    n1,
                    min(n2, n1 + last_answer_block * block_size),
                )

            clean_q_start = max(q_start, n1)
            clean_q_end = min(q_end, n2)
            if clean_q_start < clean_q_end:
                add_token_interval(blocks, 0, n0)
                add_token_interval(blocks, n1, clean_q_end)

            if q_end > n2:
                add_token_interval(blocks, max(q_start, n2), q_end)

            ordered_blocks = sorted(blocks)
            kv_num_blocks[b, 0, q_block] = len(ordered_blocks)
            if ordered_blocks:
                kv_indices[b, 0, q_block, : len(ordered_blocks)] = torch.tensor(
                    ordered_blocks, dtype=torch.int32
                )

    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks.to(device=device),
        kv_indices=kv_indices.to(device=device),
        BLOCK_SIZE=(q_block_size, kv_block_size),
        mask_mod=mask_mod,
        seq_lengths=(int(total_len), int(total_len)),
    )


def _block_index_b2(offset):
    return offset // 2


def _block_index_b4(offset):
    return offset // 4


def _block_index_b8(offset):
    return offset // 8


def make_block_diff_mask_mod(prompt_lens, answer_lens, block_size: int, *, q_start: int = 0, kv_start: int = 0):
    """Build a FlexAttention mask_mod for BBQ token indices."""
    prompt_lens_t = prompt_lens
    answer_lens_t = answer_lens
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    # Literal divisors prevent Dynamo from promoting a changed curriculum
    # block size into a costly runtime integer division inside attention.
    # Sequence lengths retain the original automatic dynamic-shape behavior.
    block_index = {2: _block_index_b2, 4: _block_index_b4, 8: _block_index_b8}.get(block_size)
    if block_index is None:
        def block_index(offset):
            return offset // block_size

    def mask_mod(b, h, q_idx, kv_idx):
        del h
        prompt_len = prompt_lens_t[b]
        answer_len = answer_lens_t[b]
        noisy_start = prompt_len
        clean_start = prompt_len + answer_len
        pad_start = prompt_len + 2 * answer_len

        q_global = q_idx + q_start
        kv_global = kv_idx + kv_start

        q_prompt = q_global < noisy_start
        q_noisy = (q_global >= noisy_start) & (q_global < clean_start)
        q_clean = (q_global >= clean_start) & (q_global < pad_start)
        q_pad = q_global >= pad_start

        kv_prompt = kv_global < noisy_start
        kv_noisy = (kv_global >= noisy_start) & (kv_global < clean_start)
        kv_clean = (kv_global >= clean_start) & (kv_global < pad_start)

        q_noisy_offset = q_global - noisy_start
        q_clean_offset = q_global - clean_start
        kv_noisy_offset = kv_global - noisy_start
        kv_clean_offset = kv_global - clean_start

        prompt_rule = kv_prompt & (kv_global <= q_global)
        clean_rule = kv_prompt | (kv_clean & (kv_clean_offset <= q_clean_offset))
        noisy_rule = (
            kv_prompt
            | (kv_clean & (block_index(kv_clean_offset) < block_index(q_noisy_offset)))
            | (
                kv_noisy
                & (block_index(kv_noisy_offset) == block_index(q_noisy_offset))
                & (kv_noisy_offset <= q_noisy_offset)
            )
        )
        pad_rule = kv_global == q_global
        return (
            (q_prompt & prompt_rule)
            | (q_noisy & noisy_rule)
            | (q_clean & clean_rule)
            | (q_pad & pad_rule)
        )

    mask_mod._bbq_block_size = block_size
    return mask_mod


def _add_local_block_range(
    blocks,
    start: int,
    end: int,
    *,
    kv_start: int,
    kv_len: int,
    total_kv_blocks: int,
    flex_tile: int,
):
    start = max(int(start), int(kv_start))
    end = min(int(end), int(kv_start) + int(kv_len))
    if end <= start:
        return
    first = max(0, (start - kv_start) // flex_tile)
    last = min(total_kv_blocks - 1, (end - 1 - kv_start) // flex_tile)
    for block_id in range(first, last + 1):
        blocks.add(block_id)


def _candidate_kv_blocks_for_q_tile(
    prompt_len: int,
    answer_len: int,
    block_size: int,
    total_len: int,
    q_block: int,
    *,
    q_start: int,
    q_len: int,
    kv_start: int,
    kv_len: int,
    total_kv_blocks: int,
    flex_tile: int,
):
    q_tile_start = q_start + q_block * flex_tile
    q_tile_end = min(q_tile_start + flex_tile, q_start + q_len)
    noisy_start = prompt_len
    clean_start = prompt_len + answer_len
    pad_start = prompt_len + 2 * answer_len
    blocks = set()

    def add_range(start, end):
        _add_local_block_range(
            blocks,
            start,
            end,
            kv_start=kv_start,
            kv_len=kv_len,
            total_kv_blocks=total_kv_blocks,
            flex_tile=flex_tile,
        )

    prompt_q_start = q_tile_start
    prompt_q_end = min(q_tile_end, noisy_start)
    if prompt_q_start < prompt_q_end:
        add_range(0, prompt_q_end)

    noisy_q_start = max(q_tile_start, noisy_start)
    noisy_q_end = min(q_tile_end, clean_start)
    if noisy_q_start < noisy_q_end:
        add_range(0, noisy_start)
        answer_q_start = noisy_q_start - noisy_start
        answer_q_end = noisy_q_end - noisy_start
        min_diff_block = answer_q_start // block_size
        max_diff_block = (answer_q_end - 1) // block_size

        clean_end = min(answer_len, max_diff_block * block_size)
        add_range(clean_start, clean_start + clean_end)

        noisy_token_start = min_diff_block * block_size
        noisy_token_end = min(answer_len, (max_diff_block + 1) * block_size)
        add_range(noisy_start + noisy_token_start, noisy_start + noisy_token_end)

    clean_q_start = max(q_tile_start, clean_start)
    clean_q_end = min(q_tile_end, pad_start)
    if clean_q_start < clean_q_end:
        add_range(0, noisy_start)
        add_range(clean_start, clean_q_end)

    if q_tile_end > pad_start:
        add_range(max(q_tile_start, pad_start), min(q_tile_end, total_len))

    if not blocks:
        fallback = 0
        if kv_start <= q_tile_start < kv_start + kv_len:
            fallback = (q_tile_start - kv_start) // flex_tile
        blocks.add(min(max(fallback, 0), total_kv_blocks - 1))

    return sorted(blocks)


def _build_sparse_block_diff_mask(
    prompt_lens,
    answer_lens,
    block_size: int,
    total_len: int,
    bsz: int,
    device,
    mask_mod,
    *,
    q_start: int,
    q_len: int,
    kv_start: int,
    kv_len: int,
    flex_tile: int,
):
    total_q_blocks = round_up_to_multiple(q_len, flex_tile) // flex_tile
    total_kv_blocks = round_up_to_multiple(kv_len, flex_tile) // flex_tile
    prompt_cpu = [int(x) for x in prompt_lens.detach().cpu().tolist()]
    answer_cpu = [int(x) for x in answer_lens.detach().cpu().tolist()]

    kv_num_blocks_cpu = torch.empty((bsz, 1, total_q_blocks), dtype=torch.int32)
    kv_indices_cpu = torch.zeros((bsz, 1, total_q_blocks, total_kv_blocks), dtype=torch.int32)

    for b in range(bsz):
        for q_block in range(total_q_blocks):
            candidates = _candidate_kv_blocks_for_q_tile(
                prompt_cpu[b],
                answer_cpu[b],
                block_size,
                total_len,
                q_block,
                q_start=q_start,
                q_len=q_len,
                kv_start=kv_start,
                kv_len=kv_len,
                total_kv_blocks=total_kv_blocks,
                flex_tile=flex_tile,
            )
            kv_num_blocks_cpu[b, 0, q_block] = len(candidates)
            if candidates:
                kv_indices_cpu[b, 0, q_block, : len(candidates)] = torch.tensor(
                    candidates, dtype=torch.int32
                )

    return BlockMask.from_kv_blocks(
        kv_num_blocks_cpu.to(device=device),
        kv_indices_cpu.to(device=device),
        BLOCK_SIZE=flex_tile,
        mask_mod=mask_mod,
        seq_lengths=(q_len, kv_len),
    )


def build_block_diff_mask(
    prompt_lens,
    answer_lens,
    block_size: int,
    total_len: int,
    bsz: int,
    device,
    *,
    sparse: bool = True,
    q_start: int = 0,
    q_len: Optional[int] = None,
    kv_start: int = 0,
    kv_len: Optional[int] = None,
    flex_tile: int = FLEX_TILE,
):
    q_len = int(total_len) if q_len is None else int(q_len)
    kv_len = int(total_len) if kv_len is None else int(kv_len)
    q_start = int(q_start)
    kv_start = int(kv_start)
    total_len = int(total_len)
    if total_len <= 0:
        raise ValueError(f"total_len must be positive, got {total_len}")
    if q_len <= 0 or kv_len <= 0:
        raise ValueError(f"q_len and kv_len must be positive, got q_len={q_len} kv_len={kv_len}")
    if q_start < 0 or kv_start < 0:
        raise ValueError(f"q_start and kv_start must be non-negative, got {q_start} {kv_start}")
    if q_start + q_len > total_len or kv_start + kv_len > total_len:
        raise ValueError(
            "local mask window exceeds total_len: "
            f"q=[{q_start}, {q_start + q_len}) kv=[{kv_start}, {kv_start + kv_len}) "
            f"total_len={total_len}"
        )

    mask_mod = make_block_diff_mask_mod(
        prompt_lens, answer_lens, block_size, q_start=q_start, kv_start=kv_start
    )
    if sparse:
        return _build_sparse_block_diff_mask(
            prompt_lens,
            answer_lens,
            block_size,
            total_len,
            bsz,
            device,
            mask_mod,
            q_start=q_start,
            q_len=q_len,
            kv_start=kv_start,
            kv_len=kv_len,
            flex_tile=flex_tile,
        )
    return create_block_mask(
        mask_mod,
        B=bsz,
        H=None,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        device=device,
    )


def context_parallel_local_bounds(
    total_len: int,
    context_parallel_size: int,
    context_parallel_rank: int,
    *,
    chunk_size: int = 0,
) -> Tuple[int, int]:
    if context_parallel_size <= 0:
        raise ValueError(f"context_parallel_size must be positive, got {context_parallel_size}")
    if not 0 <= context_parallel_rank < context_parallel_size:
        raise ValueError(
            f"context_parallel_rank must be in [0, {context_parallel_size}), got {context_parallel_rank}"
        )
    if total_len % context_parallel_size != 0:
        raise ValueError(
            f"total_len={total_len} must be divisible by context_parallel_size={context_parallel_size}"
        )
    local_len = total_len // context_parallel_size
    if chunk_size and local_len % chunk_size != 0:
        raise ValueError(f"local_len={local_len} must be divisible by chunk_size={chunk_size}")
    return context_parallel_rank * local_len, local_len


def build_rank_local_block_diff_mask(
    prompt_lens,
    answer_lens,
    block_size: int,
    total_len: int,
    bsz: int,
    device,
    *,
    context_parallel_size: int,
    context_parallel_rank: int,
    chunk_size: int = 0,
    sparse: bool = True,
    kv_start: int = 0,
    kv_len: Optional[int] = None,
    flex_tile: int = FLEX_TILE,
):
    q_start, q_len = context_parallel_local_bounds(
        total_len,
        context_parallel_size,
        context_parallel_rank,
        chunk_size=chunk_size,
    )
    return build_block_diff_mask(
        prompt_lens,
        answer_lens,
        block_size,
        total_len,
        bsz,
        device,
        sparse=sparse,
        q_start=q_start,
        q_len=q_len,
        kv_start=kv_start,
        kv_len=total_len if kv_len is None else kv_len,
        flex_tile=flex_tile,
    )


@torch.no_grad()
def vocab_parallel_topk_contains(logits, targets, top_k: int):
    """Check whether each target is in the global top-k of sharded logits."""
    if logits.ndim != 2 or targets.shape != logits.shape[:1]:
        raise ValueError("Expected logits [tokens, vocab_shard] and targets [tokens]")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if logits.shape[0] == 0:
        return torch.empty_like(targets, dtype=torch.bool)

    local_vocab = int(logits.shape[-1])
    local_k = min(top_k, local_vocab)
    local_values, local_indices = logits.detach().topk(local_k, dim=-1)
    mp_world_size = int(get_model_parallel_world_size())
    if mp_world_size == 1:
        top_indices = local_indices
    else:
        mp_group = get_model_parallel_group()
        gathered_values = [torch.empty_like(local_values) for _ in range(mp_world_size)]
        gathered_indices = [torch.empty_like(local_indices) for _ in range(mp_world_size)]
        torch.distributed.all_gather(gathered_values, local_values.contiguous(), group=mp_group)
        torch.distributed.all_gather(gathered_indices, local_indices.contiguous(), group=mp_group)
        candidate_values = torch.cat(gathered_values, dim=-1)
        candidate_indices = torch.cat(
            [indices + rank * local_vocab for rank, indices in enumerate(gathered_indices)],
            dim=-1,
        )
        winner_indices = candidate_values.topk(min(top_k, candidate_values.shape[-1]), dim=-1).indices
        top_indices = candidate_indices.gather(-1, winner_indices)
    return (top_indices == targets.unsqueeze(-1)).any(dim=-1)


def vocab_parallel_total_variation_detached_target(
    source_logits,
    target_logits,
    fp32: bool = True,
):
    """Return per-token DeepSpec-style probability L1 over vocab-parallel logits."""
    return _vocab_parallel_total_variation(
        source_logits,
        target_logits,
        fp32=fp32,
    )


def compute_block_diffusion_loss(cfg, model, tokenizer, x, y, *, noise_iteration: int = 0):
    """Compute the online BBQ multi-span loss on the xllm Transformer path."""
    cp_size = int(getattr(model, "context_parallel_size", cfg.context_parallel_size))
    cp_rank = int(getattr(model, "context_parallel_rank", cfg.context_parallel_rank))
    model_chunk_size = int(getattr(model, "chunk_size", 0) or 0)
    pad_multiple = bbq_pad_multiple(cp_size, model_chunk_size)
    mp_group = (
        get_model_parallel_group()
        if get_model_parallel_world_size() > 1
        else None
    )
    is_mp_leader = (
        mp_group is None
        or torch.distributed.get_rank(group=mp_group) == 0
    )
    noise_generator = None
    if getattr(cfg.blockdiff, "noise", None) == "uniform" and is_mp_leader:
        noise_seed = (
            int(cfg.seed)
            + 1_000_003 * int(noise_iteration)
            + 10_000_019 * int(cfg.data_parallel_rank)
        ) % (2**63 - 1)
        noise_generator = torch.Generator(device=x.device)
        noise_generator.manual_seed(noise_seed)
    packed = build_full_sequence_multispan_batch(
        x,
        y,
        cfg.blockdiff,
        tokenizer.vocab_size,
        pad_multiple=pad_multiple,
        noise_generator=noise_generator,
        model_parallel_group=mp_group,
    )
    kl_teacher_base_model = bool(getattr(cfg.blockdiff, "kl_teacher_base_model", False))
    concat_ids = packed["concat_ids"]
    if mp_group is not None:
        reference_concat_ids = concat_ids.clone()
        leader_global_rank = torch.distributed.get_global_rank(mp_group, 0)
        torch.distributed.broadcast(
            reference_concat_ids,
            src=leader_global_rank,
            group=mp_group,
        )
        if not torch.equal(concat_ids, reference_concat_ids):
            raise RuntimeError(
                "Different BBQ concat_ids detected in the same model-parallel group"
            )
    total_len = packed["total_len"]
    q_start, q_len = context_parallel_local_bounds(
        total_len,
        cp_size,
        cp_rank,
        chunk_size=model_chunk_size,
    )
    block_mask = build_rank_local_block_diff_mask(
        packed["prompt_lens"],
        packed["answer_lens"],
        int(cfg.blockdiff.block_size),
        total_len,
        int(x.shape[0]),
        x.device,
        context_parallel_size=cp_size,
        context_parallel_rank=cp_rank,
        chunk_size=model_chunk_size,
        sparse=bool(getattr(cfg.blockdiff, "sparse_block_mask", True)),
    )
    position_ids = packed["position_ids"]
    active_lora_mask = packed["lora_mask"] if kl_teacher_base_model else None
    rectifier = getattr(model, "rectifier", None)
    if rectifier is not None:
        _validate_rectifier_teacher_layout(packed, kl_teacher_base_model)

    local_hidden, aux_loss, _ = model(
        tokens=concat_ids,
        targets=None,
        token_mask=None,
        multi_segments=False,
        moe_router_load_balancing_type=cfg.moe_router_load_balancing_type,
        deterministic=cfg.deterministic,
        block_mask=block_mask,
        position_ids=position_ids,
        return_hidden_states=True,
        lora_mask=active_lora_mask,
    )
    assert aux_loss is None, "Aux loss is not supported for BBQ xllm path yet"
    hidden = gather_copy_context_parallel_region(local_hidden, dim=1)
    output_layer = _get_output_layer(model)
    confidence_head = getattr(model, "confidence_head", None)
    tv_loss_weight, confidence_head_alpha = _validate_bbq_loss_config(
        cfg.blockdiff,
        getattr(cfg, "model", None),
    )
    if confidence_head_alpha > 0.0 and confidence_head is None:
        raise ValueError("model.confidence_head_alpha > 0 requires model.confidence_head to be enabled")
    confidence_with_rectifier = bool(
        getattr(getattr(cfg, "model", None), "confidence_head_with_rectifier", True)
    )
    confidence_detach_features = bool(
        getattr(getattr(cfg, "model", None), "confidence_head_detach_features", True)
    )
    if confidence_head is not None and confidence_with_rectifier and rectifier is None:
        raise ValueError("confidence_head_with_rectifier requires an enabled rectifier")
    chunk_size = int(getattr(cfg.blockdiff, "selective_logits_chunk_size", 0) or 0)

    kl_noisy = packed["kl_noisy_flat"]
    kl_clean = packed["kl_clean_flat"]
    if chunk_size <= 0:
        chunk_size = _data_parallel_max_count(
            max(int(kl_noisy.numel()), 1),
            x.device,
        )

    local_kl_count = int(kl_noisy.numel())
    global_kl_count = _data_parallel_max_count(local_kl_count, x.device)

    def zero_loss():
        return hidden.sum() * 0.0

    compute_acceptance_proxy = True
    checkpoint_tv_loss = bool(getattr(cfg.blockdiff, "checkpoint_kl_loss", True))
    recall16_hits = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
    recall16_counts = torch.zeros_like(recall16_hits)
    use_base_teacher = (
        kl_teacher_base_model
        and global_kl_count > 0
        and (tv_loss_weight > 0.0 or compute_acceptance_proxy)
    )

    teacher_hidden = hidden
    teacher_total_len = total_len
    teacher_clean_idx = kl_clean

    def tv_recall_from_hidden(noisy_hidden, clean_hidden, previous_ids, rectifier_active, recall_targets):
        normalized_hidden = None
        if rectifier is not None or confidence_head is not None:
            raw_logits, normalized_hidden = output_layer(
                noisy_hidden.unsqueeze(0), None, return_normalized_hidden=True
            )
            normalized_hidden = normalized_hidden.squeeze(0)
            noisy_logits = raw_logits.squeeze(0)
            if rectifier is not None:
                correction = rectifier(normalized_hidden, previous_ids)
                noisy_logits = noisy_logits + correction.float() * rectifier_active[:, None]
            noisy_logits = _maybe_cast_logits(cfg, noisy_logits)
        else:
            noisy_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, noisy_hidden))
        with torch.no_grad():
            if use_base_teacher:
                with disable_lora(model):
                    clean_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, clean_hidden))
            else:
                clean_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, clean_hidden))
            recall_logits = noisy_logits if kl_teacher_base_model else clean_logits
            recall_hits = vocab_parallel_topk_contains(
                recall_logits,
                recall_targets,
                16,
            ).float()
            recall_counts = (recall_targets != IGNORE_INDEX).to(torch.float32)
        tv_loss = vocab_parallel_total_variation_detached_target(
            noisy_logits,
            clean_logits,
            fp32=cfg.blockdiff.kl_fp32,
        ).float()
        confidence_mask = recall_counts
        zero_tokens = torch.zeros_like(tv_loss, dtype=torch.float32)
        confidence_loss_tokens = zero_tokens
        confidence_abs_error_tokens = zero_tokens
        confidence_bias_tokens = zero_tokens
        confidence_pred_tokens = zero_tokens
        confidence_target_tokens = zero_tokens
        if confidence_head is not None:
            confidence_targets = (1.0 - 0.5 * tv_loss.detach()).clamp(0.0, 1.0)
            confidence_features = normalized_hidden
            if confidence_with_rectifier:
                previous_features = _rectifier_previous_features(rectifier, previous_ids).to(
                    dtype=confidence_features.dtype
                )
                confidence_features = torch.cat(
                    (confidence_features, previous_features),
                    dim=-1,
                )
            if confidence_detach_features:
                confidence_features = confidence_features.detach()
            confidence_logits = confidence_head(confidence_features).float()
            confidence_loss_tokens = F.binary_cross_entropy_with_logits(
                confidence_logits,
                confidence_targets,
                reduction="none",
            ) * confidence_mask
            with torch.no_grad():
                confidence_probs = confidence_logits.sigmoid()
                confidence_error = confidence_probs - confidence_targets
                confidence_abs_error_tokens = confidence_error.abs() * confidence_mask
                confidence_bias_tokens = confidence_error * confidence_mask
                confidence_pred_tokens = confidence_probs * confidence_mask
                confidence_target_tokens = confidence_targets * confidence_mask
        return (
            tv_loss,
            recall_hits,
            recall_counts,
            confidence_loss_tokens,
            confidence_abs_error_tokens,
            confidence_bias_tokens,
            confidence_pred_tokens,
            confidence_target_tokens,
        )

    # position_decay: weight the TV row at block position j by exp(-j / (B - 1)) (B = 8 gives exp(-j / 7)),
    # normalized by the weight mass of this rank's rows. The unweighted TV stays the logged tv_loss.
    position_decay_tv = (
        _normalize_tv_loss_type(getattr(cfg.blockdiff, "tv_loss_type", "uniform")) == "position_decay"
    )
    if global_kl_count > 0:
        tv_loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        tv_weighted_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        tv_weight_mass = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_loss_sum = zero_loss()
        confidence_abs_error_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_bias_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_pred_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_target_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_count = torch.zeros((), device=x.device, dtype=torch.float32)
        acceptance_proxy_metrics = _acceptance_proxy_accumulators(
            x.new_empty((0,), dtype=torch.float32),
            packed["kl_answer_pos"].new_empty((0,)),
            cfg.blockdiff.block_size,
        )
        for start in range(0, global_kl_count, chunk_size):
            project_rows = min(chunk_size, global_kl_count - start)
            local_rows = min(project_rows, max(local_kl_count - start, 0))
            end = start + local_rows
            noisy_hidden = _gather_flat_rows(hidden, kl_noisy[start:end], total_len)
            clean_hidden = _gather_flat_rows(
                teacher_hidden,
                teacher_clean_idx[start:end],
                teacher_total_len,
            )
            noisy_hidden = _pad_hidden_rows(noisy_hidden, project_rows)
            clean_hidden = _pad_hidden_rows(clean_hidden, project_rows)
            block_pos = packed["kl_answer_pos"][start:end] % cfg.blockdiff.block_size
            previous_ids = torch.zeros(project_rows, dtype=torch.long, device=x.device)
            rectifier_active = torch.zeros(project_rows, dtype=torch.bool, device=x.device)
            recall_target_chunk = packed["ce_targets"].new_full((project_rows,), IGNORE_INDEX)
            recall_target_chunk[:local_rows] = packed["ce_targets"][start:end]
            if rectifier is not None or confidence_head is not None:
                previous_ids[:local_rows] = concat_ids.flatten()[kl_clean[start:end]]
            if rectifier is not None:
                rectifier_active[:local_rows] = (
                    (block_pos < int(cfg.blockdiff.block_size) - 1)
                    & (packed["ce_targets"][start:end] != IGNORE_INDEX)
                )
            (
                tv_tokens,
                recall_hits,
                recall_counts,
                confidence_loss_tokens,
                confidence_abs_error_tokens,
                confidence_bias_tokens,
                confidence_pred_tokens,
                confidence_target_tokens,
            ) = _maybe_checkpoint(
                tv_recall_from_hidden,
                noisy_hidden,
                clean_hidden,
                previous_ids,
                rectifier_active,
                recall_target_chunk,
                enabled=checkpoint_tv_loss,
            )
            tv_tokens = tv_tokens[:local_rows]
            recall_hits = recall_hits[:local_rows]
            recall_counts = recall_counts[:local_rows]
            confidence_loss_tokens = confidence_loss_tokens[:local_rows]
            confidence_abs_error_tokens = confidence_abs_error_tokens[:local_rows]
            confidence_bias_tokens = confidence_bias_tokens[:local_rows]
            confidence_pred_tokens = confidence_pred_tokens[:local_rows]
            confidence_target_tokens = confidence_target_tokens[:local_rows]
            recall_sample_ids = torch.div(
                kl_noisy[start:end], total_len, rounding_mode="floor"
            )
            recall16_hits.scatter_add_(0, recall_sample_ids, recall_hits)
            recall16_counts.scatter_add_(0, recall_sample_ids, recall_counts)
            tv_loss_sum = tv_loss_sum + tv_tokens.sum()
            if position_decay_tv:
                decay = _position_decay_weights(block_pos[:local_rows], cfg.blockdiff.block_size)
                tv_weighted_sum = tv_weighted_sum + (decay * tv_tokens).sum()
                tv_weight_mass = tv_weight_mass + decay.sum()
            if confidence_head is not None:
                confidence_loss_sum = confidence_loss_sum + confidence_loss_tokens.sum()
                confidence_abs_error_sum = confidence_abs_error_sum + confidence_abs_error_tokens.sum()
                confidence_bias_sum = confidence_bias_sum + confidence_bias_tokens.sum()
                confidence_pred_sum = confidence_pred_sum + confidence_pred_tokens.sum()
                confidence_target_sum = confidence_target_sum + confidence_target_tokens.sum()
                confidence_count = confidence_count + recall_counts.sum()
            chunk_proxy_metrics = _acceptance_proxy_accumulators(
                tv_tokens,
                block_pos,
                cfg.blockdiff.block_size,
            )
            for key, value in chunk_proxy_metrics.items():
                acceptance_proxy_metrics[key] = (
                    acceptance_proxy_metrics.get(key, value.new_zeros(())) + value
                )
        tv_loss = tv_loss_sum / max(local_kl_count, 1)
        tv_loss_monitor = tv_loss
        if position_decay_tv:
            tv_loss = tv_weighted_sum / torch.where(
                tv_weight_mass > 0, tv_weight_mass, torch.ones_like(tv_weight_mass)
            )
    else:
        tv_loss = zero_loss()
        tv_loss_monitor = tv_loss
        confidence_loss_sum = zero_loss()
        confidence_abs_error_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_bias_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_pred_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_target_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        confidence_count = torch.zeros((), device=x.device, dtype=torch.float32)
        acceptance_proxy_metrics = _acceptance_proxy_accumulators(
            x.new_empty((0,), dtype=torch.float32),
            packed["kl_answer_pos"].new_empty((0,)),
            cfg.blockdiff.block_size,
        )

    valid_recall_samples = recall16_counts > 0
    recall16_sample_sum = (
        recall16_hits / recall16_counts.clamp_min(1.0)
    ).sum()
    recall16_sample_count = valid_recall_samples.sum()

    if confidence_head is not None:
        confidence_loss = confidence_loss_sum / confidence_count.clamp_min(1.0)
    else:
        confidence_loss = zero_loss()

    loss = (tv_loss_weight * tv_loss + confidence_head_alpha * confidence_loss) / cp_size
    metrics = {
        "block_size": _detach_metric(cfg.blockdiff.block_size, device=loss.device),
        "tv_loss": _detach_metric(tv_loss_monitor),
        "_recall_at_16_sum": _detach_metric(recall16_sample_sum),
        "_recall_at_16_count": _detach_metric(recall16_sample_count),
        "forward_seq_len": _detach_metric(total_len, device=loss.device),
        "local_forward_seq_len": _detach_metric(q_len, device=loss.device),
    }
    if position_decay_tv:
        metrics["position_decay_tv_loss"] = _detach_metric(tv_loss)
    if confidence_head is not None:
        confidence_den = confidence_count.clamp_min(1.0)
        metrics.update({
            "confidence_loss": _detach_metric(confidence_loss),
            "confidence_abs_error": _detach_metric(confidence_abs_error_sum / confidence_den),
            "confidence_bias": _detach_metric(confidence_bias_sum / confidence_den),
            "confidence_pred_mean": _detach_metric(confidence_pred_sum / confidence_den),
            "confidence_target_mean": _detach_metric(confidence_target_sum / confidence_den),
        })
    metrics.update(acceptance_proxy_metrics)
    return loss, metrics


@dataclass
class State:
    step: int
    scale: float
    scale_updates: int
    clip_cumulative: int
    # Real (non-pad) tokens consumed, summed over data-parallel replicas.
    n_real_tokens: int = 0


def manual_seed(cfg: TrainerConf):
    logger.info(
        f"Initializing torch seed to {cfg.seed}"
    )
    set_random_seed(cfg.seed)


def initialize_run(cfg: TrainerConf):
    global_rank = get_global_rank()
    # init dump dir / dump parameters / logger file handler
    assert cfg.dump_dir != "", "Please specify dump dir."
    dump_dir = Path(cfg.dump_dir)
    mkdir([dump_dir], global_rank == 0, exist_ok=True)

    # log restart infos before doing anything
    restart_infos = log_restart_infos(
        dump_dir=cfg.dump_dir,
        global_rank=global_rank,
        step=get_last_restart_step(cfg.dump_dir, global_rank),
    )
    logger.warning(f"restart infos: {restart_infos}")

    # initialize signal handler
    init_signal_handler()

    # initialize distributed mode / model parallel
    logger.info("Starting init of torch.distributed...")
    slurm_cfg = init_torch_distributed(cfg.nccl_timeout)
    cfg.slurm.set_values(*slurm_cfg)
    logger.info("Done init of torch.distributed.")

    logger.info("Starting init of model parallel...")
    initialize_model_parallel(cfg.model_parallel_size, cfg.context_parallel_size, cfg.nccl_timeout)
    logger.info("Done init of model parallel.")

    logger.info(
        f"Global rank: {cfg.slurm.global_rank} -- "
        f"model   parallel rank: {cfg.model_parallel_rank}/{cfg.model_parallel_size} -- "
        f"context parallel rank: {cfg.context_parallel_rank}/{cfg.context_parallel_size} -- "
        f"data    parallel rank: {cfg.data_parallel_rank}/{cfg.data_parallel_size}"
    )

    if cfg.slurm.is_master:
        with open(Path(cfg.dump_dir) / "config.json", "w") as f:
            json.dump(cfg.to_dict(), f, sort_keys=True, indent=4)
        add_logger_file_handler(os.path.join(cfg.dump_dir, "train.log"))

    # print env info
    if cfg.slurm.is_slurm_job:
        logger.info("Environment values omitted from logs.")
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"NCCL version: {torch.cuda.nccl.version()}")  # type: ignore


def get_optim_state(
    model,
    optimizer,
    dcp,
    scheduler,
    state: State,
    data_iterator: DataIterator,
    timings: Timings
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    optim_state_dict = get_sharded_optimizer_state(model, optimizer, dcp)
    next_position = data_iterator.get_position()
    position_is_next = hasattr(data_iterator, "_row_stride") and next_position is not None
    if position_is_next:
        next_position = [int(next_position[0]), int(next_position[1]) + int(data_iterator._row_stride)]
    training_state_dict = {
        "scheduler": scheduler.state_dict(),
        "step": state.step,
        "scale": state.scale,
        "scale_updates": state.scale_updates,
        "clip_cumulative": state.clip_cumulative,
        "n_real_tokens": state.n_real_tokens,
        "file_position": next_position,
        "file_position_is_next": position_is_next,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "timings": timings.to_dict(),
    }
    return optim_state_dict, training_state_dict


def set_optim_state(
    scheduler,
    reloaded_training_state_dict,
    state: State,
    data_iterator: DataIterator,
    timings: Timings,
    opt_cfg: OptimConf,
    phase_start_steps: Tuple[int, ...] = (),
):
    # setting LR manually to support overwriting during training from the same state
    reloaded_training_state_dict["scheduler"]["base_lrs"] = [opt_cfg.lr]
    scheduler.load_state_dict(reloaded_training_state_dict["scheduler"])
    state.step, state.scale, state.scale_updates, state.clip_cumulative = (
        reloaded_training_state_dict["step"],
        reloaded_training_state_dict["scale"],
        reloaded_training_state_dict["scale_updates"],
        reloaded_training_state_dict["clip_cumulative"],
    )
    if "n_real_tokens" in reloaded_training_state_dict:
        state.n_real_tokens = int(reloaded_training_state_dict["n_real_tokens"])
    else:
        logger.warning(
            "Checkpoint has no n_real_tokens (saved before real-token counting); "
            "n_tokens/total_train_token count only the tokens consumed after this resume."
        )
    timings.load_state_dict(reloaded_training_state_dict.get("timings", {}))  # ok if timings not here
    saved_position = reloaded_training_state_dict["file_position"]
    if (hasattr(data_iterator, "set_position_after_consumed")
            and not reloaded_training_state_dict.get("file_position_is_next", False)):
        data_iterator.set_position_after_consumed(saved_position)
    else:
        data_iterator.set_position(saved_position)
    logger.info(
        f"Reloaded training state. "
        f"Last step: {state.step} - Last scale: {state.scale} - Last clip_cumulative: {state.clip_cumulative}"
    )
    actual_scheduler_step = scheduler._step_count - 1
    expected_scheduler_step = scheduler_step_for_global_step(
        state.step,
        phase_start_steps,
    )
    if actual_scheduler_step != expected_scheduler_step:
        raise RuntimeError(
            "Step mismatch: "
            f"scheduler={actual_scheduler_step}/expected={expected_scheduler_step} "
            f"global={state.step} phase_starts={phase_start_steps}"
        )


def q_xt(x, block_size, vocab_size, causal_start=-1, causal_end=-1):
    """Computes the noisy sample xt.
    """
    batch_size, num_tokens = x.shape
    alpha_t = torch.rand(batch_size,
                         math.ceil(num_tokens / block_size),
                         device=x.device)
    num_clean_tokens = (
      (alpha_t * block_size).sort(
        dim=-1, descending=True)[0]).to(torch.int)
    clean_tokens_indices = (
      torch.arange(block_size, device=x.device)[None, None, :]
      < num_clean_tokens[:, :, None]).reshape(batch_size, -1)
    clean_tokens_indices = clean_tokens_indices[:, :num_tokens]
    assert clean_tokens_indices.shape == x.shape

    if causal_start >= 0 and causal_end >= 0:
        diffusion_timestep = causal_start + (
            causal_end - causal_start) * torch.rand(batch_size, device=x.device)
        diffusion_timestep = (diffusion_timestep * num_tokens).round().to(torch.long)
        indices = torch.arange(num_tokens, device=x.device).unsqueeze(0)
        shifted = indices - diffusion_timestep.unsqueeze(1)
        fill_mask = shifted < 0
        shifted = shifted.clamp(min=0)
        clean_tokens_indices = clean_tokens_indices.gather(1, shifted)
        clean_tokens_indices[fill_mask] = True

    uniform_tensor = torch.randint(
        0, vocab_size, x.shape, device=x.device, dtype=x.dtype)
    xt = torch.where(clean_tokens_indices, x, uniform_tensor)
    return xt


def kl_divergence(teacher_logits, student_logits):
    teacher_log_probs = torch.nn.functional.log_softmax(
        teacher_logits.detach(), dim=-1)
    student_log_probs = torch.nn.functional.log_softmax(student_logits, dim=-1)
    return torch.nn.functional.kl_div(
        student_log_probs,
        teacher_log_probs,
        reduction='none',
        log_target=True).sum(-1)


def compute_diffusion_loss(
    cfg: TrainerConf, model, tokenizer, x, y, teacher_logits, mask,
    weighting=False):
    diffusion_x = q_xt(
        x, cfg.diffusion.block_size, tokenizer.vocab_size,
        causal_start=cfg.diffusion.causal_start,
        causal_end=cfg.diffusion.causal_end)
    diffusion_logits, _, _ = model(
        tokens=diffusion_x, targets=None, token_mask=mask, multi_segments=cfg.multi_segments,
        moe_router_load_balancing_type=cfg.moe_router_load_balancing_type,
        deterministic=cfg.deterministic)
    if cfg.diffusion.loss_type == "ce":
        diffusion_loss = vocab_parallel_cross_entropy(diffusion_logits, y)
    elif cfg.diffusion.loss_type == "fwd_kl":
        diffusion_loss = kl_divergence(
            teacher_logits=teacher_logits, student_logits=diffusion_logits)
    elif cfg.diffusion.loss_type == "bwd_kl":
        diffusion_loss = kl_divergence(
            teacher_logits=diffusion_logits, student_logits=teacher_logits)
    if mask is not None:
        diffusion_loss = diffusion_loss * mask.to(diffusion_loss)
    assert diffusion_loss.shape == diffusion_x.shape
    if weighting:
        diffusion_loss = diffusion_loss / torch.mean(
            (x != diffusion_x).float(), dim=-1, keepdim=True)
    return diffusion_loss


def main(cfg: TrainerConf):
    gc.disable()
    t_start = timer()

    # initialize distributed mode / signal handler / model parallel
    initialize_run(cfg)

    # set up wandb
    if has_wandb and cfg.slurm.is_master and cfg.log_wandb:
        # wandb.require(experiment="service")
        wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=cfg.wandb_name or os.path.basename(cfg.dump_dir.rstrip(os.sep)),
            id=os.environ.get("WANDB_RUN_ID") or None,
            resume=os.environ.get("WANDB_RESUME") or None,
            config=cfg.to_dict(),
        )

    # random seed & enable tf32
    manual_seed(cfg)
    torch.backends.cuda.matmul.allow_tf32 = True

    if cfg.blockdiff.enabled:
        assert cfg.model.arch == "transformer", "BBQ xllm online attention mask currently supports model.arch=transformer only"
        assert cfg.model.efficient_attn is None, "BBQ xllm native block mask currently requires model.efficient_attn=None"

    # tokenizer / data iterator
    tokenizer = build_tokenizer(cfg.tokenizer)
    data_iterator: DataIterator = build_training_iterator(tokenizer, cfg)

    # only process 0 prints
    if cfg.slurm.global_rank > 0 and cfg.disable_workers_print:
        logger.info(f"No print for worker {cfg.slurm.global_rank}")
        logger.disabled = True

    # model / optimizer paths
    model_path, optim_path, training_state_path = get_latest_checkpoint_paths_for_sharded_states(
        cfg.dump_dir, cfg.slurm.global_rank, cfg.fully_sharded_size, cfg.dcp_for_optimizer
    )
    assert (model_path is None) == (optim_path is None)
    if model_path is not None and cfg.data_position_checkpoint_dir:
        raise ValueError(
            "data_position_checkpoint_dir cannot be combined with a normal dump_dir resume"
        )
    if model_path is None:
        restore_data_position_only(cfg, data_iterator)

    logger.info("Start building of model...")
    if cfg.model.rectifier_type != "none" and get_model_parallel_world_size() > 1:
        # The model can split the rectifier over TP, but only the MoVA trainer
        # sums its replicated W1 gradient over TP (sum_tp_replicated_lora_grads).
        raise ValueError("The BBQ trainer supports the rectifier only with model_parallel_size=1")
    cfg.model.vocab_size = tokenizer.vocab_size
    model = build_model(
        cfg.model, dtype=cfg.dtype,
        fully_sharded_size=cfg.fully_sharded_size,
        fp32_reduce_scatter=cfg.fp32_reduce_scatter,
        reshard_after_forward=cfg.reshard_after_forward,
        forward_prefetch=cfg.forward_prefetch, tokenizer=tokenizer
    )
    torch.cuda.empty_cache()
    gc.collect(2)
    logger.info(model)
    # logging number parameters
    logger.info("Computing total number of parameters...")
    num_parameters(model, cfg)
    total_params, activated_params, embed_params = model.num_parameters()
    logger.info(f"Total num. parameters: {total_params}.")
    logger.info(f"Activated  parameters: {activated_params}.")
    logger.info(f"Embedding  parameters: {embed_params}.")
    # dump dir
    logger.info(f"Experiment directory: {cfg.dump_dir}")
    tflops_per_token = model.tflops_per_token(cfg.seq_len)

    # build optimizer / scheduler
    optimizer, scheduler = build_optimizer(model, cfg.optim, cfg.steps, cfg.dtype)

    # setup loggers
    enable_loggers = cfg.slurm.is_master and not cfg.disable_logging
    enable_wandb = cfg.slurm.is_master and cfg.log_wandb and has_wandb
    to_log = ["train", "optim", "timings", "cluster_checks"]
    if cfg.async_eval_ngpus < 1:
        to_log.append("eval")
    if cfg.enable_loss_tracker and cfg.iter_type == "multi":
        to_log.append("loss")
        loss_tracker = LossTracker(data_iterator.src_names)
    else:
        loss_tracker = None

    mloggers: Dict[str, MetricLogger] = {
        k: build_mlogger(cfg.dump_dir, k, enable_loggers, enable_wandb) for k in to_log
    }

    model.train()
    state = State(step=0, scale=1.0, scale_updates=0, clip_cumulative=0)
    gpu_monitor = GPUMonitor()
    timings = Timings()
    checkpointer = make_checkpointer(
        async_checkpointing=cfg.async_checkpointing,
        dump_dir=cfg.dump_dir,
        global_rank=cfg.slurm.global_rank,
        world_size=cfg.slurm.world_size,
        keep_last=cfg.keep_n_last_checkpoints,
        keep_checkpoint_every_step=checkpoint_keep_periods(cfg),
        cfg=cfg,
    )

    # reload model if available
    if model_path is not None:
        logger.info(f"Reloading model checkpoint from {model_path} ...")
        hsdp_group = get_hybrid_shard_data_parallel_group()
        # reload sharded model state
        reloaded_model_state_dict = get_model_state(model, full_state=False)
        model_load_state_dict = _checkpoint_load_state_with_fresh_missing(
            reloaded_model_state_dict,
            model_path,
            fresh_prefixes=("rectifier.", "confidence_head."),
        )
        dist_ckpt.load(model_load_state_dict, checkpoint_id=model_path, process_group=hsdp_group)
        set_model_state(model, reloaded_model_state_dict, full_state=False)
        del reloaded_model_state_dict
        logger.info("Reloaded model.")

        # reload optimizer if available
        assert optim_path is not None
        logger.info(f"Reloading optimizer checkpoint from {optim_path} ...")
        if cfg.dcp_for_optimizer:
            reloaded_optim_state_dict = get_sharded_optimizer_state(model, optimizer, cfg.dcp_for_optimizer)
            dist_ckpt.load(reloaded_optim_state_dict, checkpoint_id=optim_path, process_group=hsdp_group)
            set_sharded_optimizer_state(model, optimizer, reloaded_optim_state_dict, cfg.dcp_for_optimizer)
            del reloaded_optim_state_dict
        else:
            optim_dir = Path(optim_path).parent
            n_saved_shards = len(list(optim_dir.glob("optim*.pt")))
            expected_shards = cfg.fully_sharded_size if cfg.fully_sharded_size is not None else cfg.data_parallel_size
            if n_saved_shards != expected_shards:
                if cfg.reset_optimizer_on_mismatch:
                    logger.warning(
                        f"Optimizer checkpoint has {n_saved_shards} shards but current config "
                        f"expects {expected_shards}. reset_optimizer_on_mismatch=True, "
                        f"using fresh optimizer state."
                    )
                else:
                    logger.warning(
                        f"Optimizer checkpoint has {n_saved_shards} shards but current config "
                        f"expects {expected_shards}. Resharding optimizer state..."
                    )
                    master_rank = get_master_rank_in_replicated_group(cfg.slurm.global_rank, cfg.fully_sharded_size)
                    fsdp_rank = master_rank // get_model_parallel_world_size()
                    reloaded_optim_state_dict = reshard_optimizer_state(
                        optim_dir, optimizer, fsdp_rank, expected_shards, n_saved_shards,
                    )
                    optimizer.load_state_dict(reloaded_optim_state_dict)
                    del reloaded_optim_state_dict
            else:
                reloaded_optim_state_dict = torch.load(optim_path, map_location="cpu", weights_only=False)
                check_local_optimizer_state_layout(optimizer, reloaded_optim_state_dict)
                optimizer.load_state_dict(reloaded_optim_state_dict)
                del reloaded_optim_state_dict
        logger.info("Reloaded optimizer.")

        assert training_state_path is not None
        logger.info(f"Reloading training state checkpoint from {training_state_path} ...")
        reloaded_training_state_dict = torch.load(training_state_path, map_location="cpu", weights_only=False)
        resume_phase_start_steps = (
            staged_phase_start_steps(cfg.blockdiff, cfg.steps)
            if cfg.blockdiff.enabled and cfg.blockdiff.reset_optimizer_each_stage
            else ()
        )
        set_optim_state(
            scheduler,
            reloaded_training_state_dict,
            state,
            data_iterator,
            timings,
            cfg.optim,
            phase_start_steps=resume_phase_start_steps,
        )
    elif cfg.base_model_dir is not None:
        base_model_path, base_optim_path = get_base_model_checkpoint_path(
            cfg.base_model_dir, cfg.slurm.global_rank, cfg.fully_sharded_size, cfg.dcp_for_optimizer
        )
        logger.info(f"Reloading base model from {base_model_path} ...")
        hsdp_group = get_hybrid_shard_data_parallel_group()
        # reload base model state
        reloaded_model_state_dict = get_model_state(model, full_state=False)
        base_load_state_dict = _base_checkpoint_load_state_for_lora(reloaded_model_state_dict, base_model_path)
        dist_ckpt.load(base_load_state_dict, checkpoint_id=base_model_path, process_group=hsdp_group)
        set_model_state(model, reloaded_model_state_dict, full_state=False)
        if base_load_state_dict is not reloaded_model_state_dict:
            del base_load_state_dict
        del reloaded_model_state_dict
        logger.info("Reloaded base model.")

        if cfg.base_model_load_optimizer and base_optim_path is not None:
            logger.info(f"Reloading base optimizer checkpoint from {base_optim_path} ...")
            if cfg.dcp_for_optimizer:
                reloaded_optim_state_dict = get_sharded_optimizer_state(model, optimizer, cfg.dcp_for_optimizer)
                dist_ckpt.load(reloaded_optim_state_dict, checkpoint_id=base_optim_path, process_group=hsdp_group)
            else:
                reloaded_optim_state_dict = torch.load(base_optim_path, map_location="cpu", weights_only=True)
            set_sharded_optimizer_state(model, optimizer, reloaded_optim_state_dict, cfg.dcp_for_optimizer)
            del reloaded_optim_state_dict
        elif base_optim_path is not None and not cfg.base_model_load_optimizer:
            logger.info("Skipping base optimizer load (base_model_load_optimizer=False); using freshly built optimizer.")

    # check gpu nodes
    if cfg.cluster_check_level >= 0:
        agg_metrics = check_cluster(
            dump_dir=Path(cfg.dump_dir),
            global_rank=cfg.slurm.global_rank,
            check_level=cfg.cluster_check_level,
            step=0,
        )
        mloggers["cluster_checks"].log(agg_metrics, step=state.step)

    # build batch iterator
    logger.info("Building batch iterator ...")
    batch_iterator = iter(data_iterator)

    logger.info("Checking torch randomness...")
    check_random_for_sync(1024)
    logger.info(f"Pass torch randomness checking.")

    logger.info(
        f"Re-initializing CUDA seed to {cfg.seed} + {cfg.slurm.global_rank}"
    )
    seed = cfg.seed + cfg.slurm.global_rank
    torch.cuda.manual_seed(seed)
    if model_path is not None and "torch_rng_state" in reloaded_training_state_dict:
        torch.set_rng_state(reloaded_training_state_dict["torch_rng_state"])
        torch.cuda.set_rng_state(reloaded_training_state_dict["cuda_rng_state"])
        random.setstate(reloaded_training_state_dict["python_rng_state"])
        np.random.set_state(reloaded_training_state_dict["numpy_rng_state"])
        logger.info("Restored checkpoint RNG states and the next unread data position.")

    # training starts
    logger.info("Training starts ...")

    timings.starting += timer() - t_start

    # wps/n_tokens count real (non-pad) tokens; last_npos counts padded
    # positions (what wps/n_tokens reported before), logged as
    # positions_per_s/n_positions.
    t0, last_npos, window_real_tokens, step_real_tokens = timer(), 0, 0, 0
    # Arrow pads x with -1 and its rows may contain the tokenizer's pad id
    # (often a real special token); other iterators pad with the pad id.
    real_token_pad_id = (
        None if cfg.iter_type == "arrow" else getattr(tokenizer, "pad_id", None)
    )
    nonfinite_guard = NonFiniteGradGuard(cfg.max_consecutive_nonfinite_steps)
    losses: List[float] = []
    aux_losses: List[float] = [] if cfg.moe_router_load_balancing_type is not None else None
    grad_norms: List[float] = []
    padding_ratios: List[float] = []
    truncation_ratios: List[float] = []
    bbq_metric_buffers: Dict[str, List[Any]] = {}
    grad_accum_steps = max(1, int(cfg.gradient_accumulation_steps))
    explicit_checkpoint_steps = parse_checkpoint_steps(
        cfg.checkpoint_steps,
        cfg.steps,
    )
    if explicit_checkpoint_steps:
        logger.info(
            "Using explicit checkpoint steps: %s",
            ",".join(str(step) for step in explicit_checkpoint_steps),
        )
    benchmark_stop_after_steps = int(
        os.environ.get("XLLM_BENCHMARK_STOP_AFTER_STEPS", "0")
    )
    if benchmark_stop_after_steps < 0:
        raise ValueError(
            "XLLM_BENCHMARK_STOP_AFTER_STEPS must be non-negative"
        )
    if benchmark_stop_after_steps:
        logger.info(
            "Benchmark mode will stop cleanly after step %d while preserving "
            "the configured %d-step optimizer schedule.",
            benchmark_stop_after_steps,
            cfg.steps,
        )
    micro_step = 0
    phase_optimizer_reset_steps = (
        staged_phase_start_steps(cfg.blockdiff, cfg.steps)
        if cfg.blockdiff.enabled and cfg.blockdiff.reset_optimizer_each_stage
        else ()
    )
    last_phase_optimizer_reset_step = None
    if phase_optimizer_reset_steps:
        logger.info(
            "Phase-wise optimizer/scheduler reset enabled at completed steps %s; "
            "each new phase repeats the configured warmup.",
            phase_optimizer_reset_steps,
        )
    gc.collect()
    torch.cuda.empty_cache()
    while state.step < cfg.steps:
        if (
            state.step in phase_optimizer_reset_steps
            and state.step != last_phase_optimizer_reset_step
        ):
            logger.info(
                "Resetting optimizer and scheduler before staged phase at completed step %d.",
                state.step,
            )
            optimizer.zero_grad()
            optimizer, scheduler = build_optimizer(model, cfg.optim, cfg.steps, cfg.dtype)
            last_phase_optimizer_reset_step = state.step

        torch.cuda.reset_peak_memory_stats()
        # data loading
        t1 = timer()
        batch = next(batch_iterator)
        x = torch.from_numpy(batch.x).cuda()
        y = torch.from_numpy(batch.y).cuda()
        mask = None if batch.mask is None else torch.from_numpy(batch.mask).cuda()
        if cfg.iter_multi.packing_type == "best_fit":
            padding_ratios.append(batch.padding_ratio)
            truncation_ratios.append(batch.truncation_ratio)

        if cfg.sync_check_freq > 0 and state.step % cfg.sync_check_freq == 0:
            logger.info("Checking batch randomness at step: {}, ...".format(state.step))
            check_batch_for_sync({"x": x, "y": y, "mask": mask})
            logger.info(f"Pass batch randomness checking.")

        # fwd-bwd
        s_fwd_bwd = timer()
        timings.data_loading += s_fwd_bwd - t1

        last_npos += y.nelement()
        step_real_tokens += count_real_tokens(batch.x, real_token_pad_id)

        if cfg.blockdiff.enabled:
            cfg.blockdiff.block_size = select_training_block_size(
                cfg.blockdiff,
                state.step,
                total_steps=cfg.steps,
            )
            noise_iteration = (
                int(cfg.blockdiff.noise_iteration_offset)
                + state.step * grad_accum_steps
                + micro_step
            )
            raw_loss, bbq_metrics = compute_block_diffusion_loss(
                cfg,
                model,
                tokenizer,
                x,
                y,
                noise_iteration=noise_iteration,
            )
            for key, value in bbq_metrics.items():
                bbq_metric_buffers.setdefault(key, []).append(value)
            loss = state.scale * raw_loss
            train_loss = loss
            aux_loss = None
            tok_loss = None
        else:
            ar_logits, aux_loss, _ = model(
                tokens=x, targets=None, token_mask=mask, multi_segments=cfg.multi_segments,
                moe_router_load_balancing_type=cfg.moe_router_load_balancing_type,
                deterministic=cfg.deterministic
            )
            assert ar_logits.ndim == 3, ar_logits.shape
            seq_len  = x.shape[1]
            assert seq_len % model.context_parallel_size == 0
            seq_len = seq_len // model.context_parallel_size
            assert seq_len % model.chunk_size == 0
            start = model.context_parallel_rank * seq_len
            end = (model.context_parallel_rank + 1) * seq_len
            x = x[:, start:end]
            y = y[:, start:end]
            mask = mask[:, start:end] if mask is not None else None
            ar_loss = vocab_parallel_cross_entropy(ar_logits, y)
            if mask is not None:
                ar_loss = ar_loss * mask.to(ar_loss)

            diffusion_loss = 0.0
            if cfg.diffusion.loss_scale > 0.0:
                diffusion_loss = compute_diffusion_loss(
                    cfg=cfg, model=model, tokenizer=tokenizer,
                    x=x, y=y, teacher_logits=ar_logits, mask=mask,
                    weighting=cfg.diffusion.weighting)
            tok_loss = state.scale * (
                cfg.diffusion.ar_loss_scale * ar_loss
                + cfg.diffusion.loss_scale * diffusion_loss)

            if mask is None:
                loss = tok_loss.mean()
            else:
                num_tokens = mask.to(torch.int64).sum()
                torch.distributed.all_reduce(num_tokens, group=get_data_parallel_group())
                loss = tok_loss.sum() / (
                    num_tokens / cfg.data_parallel_size + 1e-6).to(tok_loss)

            train_loss = loss * cfg.context_parallel_size

        if aux_loss is not None:
            assert False, "Aux loss is not supported for diffusion yet"
            num_aux_loss = model.num_layers - model.num_dense_layers
            aux_loss = aux_loss * state.scale / num_aux_loss
            train_loss = train_loss + cfg.moe_aux_loss_coeff * aux_loss

        curr_loss = loss.item() / state.scale
        losses.append(curr_loss)
        if aux_loss is not None:
            aux_losses.append(aux_loss.item() / state.scale)

        train_loss = train_loss / grad_accum_steps
        train_loss.backward()
        if os.environ.get("BBQ_RECTIFIER_AUDIT") == "1":
            from rectifier_smoke_audit import audit_gradients
            audit_gradients(model, cfg, state.step + 1)
        micro_step += 1

        # calc stats
        s_stats = timer()
        timings.forward_backward += s_stats - s_fwd_bwd

        if loss_tracker is not None and tok_loss is not None:
            with torch.no_grad():
                seq_loss = (tok_loss.view_as(y).mean(dim=1) / state.scale).tolist()
                assert batch.src_names is not None
                loss_tracker.update(batch.src_names, seq_loss)

        if micro_step < grad_accum_steps:
            continue
        micro_step = 0

        # Real tokens consumed by this step over all data-parallel replicas
        # (the TP/CP ranks of one replica read the same rows).
        step_real_tokens = round(
            reduce_scalar(step_real_tokens, op='sum')
            * cfg.data_parallel_size / cfg.slurm.world_size
        )
        state.n_real_tokens += step_real_tokens
        window_real_tokens += step_real_tokens
        step_real_tokens = 0

        # grad clip
        s_clip = timer()
        timings.grad_stats += s_clip - s_stats

        clip_max_norm = cfg.optim.clip * state.scale
        grad_norm = clip_grad_norm_(fsdp_module=model, max_norm=clip_max_norm)

        # update scale / status
        overflow = False
        if cfg.loss_rescaling:
            # detect inf and nan
            if grad_norm > 500. or grad_norm != grad_norm:
                state.scale /= 2
                state.scale_updates += 1
                if state.scale < 0.1:
                    raise FloatingPointError((
                        'Minimum loss scale reached ({}). Your loss is probably exploding. '
                        'Try lowering the learning rate, using gradient clipping or increasing the batch size.'
                    ).format(state.scale))

                overflow = True
            elif grad_norm < 0.05 and state.scale < 4096:
                state.scale *= 2
                state.scale_updates += 1
        else:
            assert state.scale == 1.0

        if overflow:
            logger.warning('Overflow detected, setting loss scale to: ' + str(state.scale))
            # Drop the overflowed gradients, or they accumulate into the next step.
            optimizer.zero_grad()
            continue

        # Without loss rescaling nothing above catches a NaN/inf grad norm;
        # stepping on it would write NaN into the weights (and the next
        # checkpoint). Skip the step and drop the gradients instead.
        if nonfinite_guard.should_skip(grad_norm, state.step + 1):
            optimizer.zero_grad()
            continue

        # update step
        state.step += 1

        if grad_norm > clip_max_norm:
            state.clip_cumulative += 1

        # optim step
        s_optimize = timer()
        timings.gradient_clipping += s_optimize - s_clip

        rescale_grads(model, scale=state.scale)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # logging
        s_logging = timer()
        timings.optimize += s_logging - s_optimize

        grad_norms.append(grad_norm)
        curr_lr = float(optimizer.param_groups[0]["lr"])
        assert math.isfinite(curr_loss), f"loss is not finite:{curr_loss}"

        global_batch_size = cfg.data_parallel_size * cfg.batch_size * grad_accum_steps
        # Padded positions (what n_tokens reported before) vs real tokens.
        total_train_positions = float(global_batch_size) * cfg.seq_len * state.step
        total_train_token = float(state.n_real_tokens)
        n_tokens = total_train_token / 1e9

        optim_metrics = {
            "step": state.step,
            "lr": curr_lr,
            "avg_loss": reduce_scalar(curr_loss, op='mean'),
            "max_loss": reduce_scalar(curr_loss, op='max'),
        }
        if aux_loss is not None:
            optim_metrics.update({
                "avg_aux_loss": reduce_scalar(aux_loss, op='mean'),
                "max_aux_loss": reduce_scalar(aux_loss, op='max'),
            })
        optim_metrics.update({
            "g_norm": grad_norm / state.scale,
            "clip_cumulative": state.clip_cumulative,
            "n_tokens": n_tokens,
            "n_positions": total_train_positions / 1e9,
            "nonfinite_skips": nonfinite_guard.total,
        })
        if cfg.loss_rescaling:
            optim_metrics.update({
                "scale": state.scale,
                "scale_updates": state.scale_updates,
            })

        mloggers["optim"].log(optim_metrics, state.step)
        if loss_tracker is not None:
            mloggers["loss"].log(loss_tracker.stats(reset=True), state.step)

        if state.step % cfg.gc_collect_freq == 0:
            gc.collect()

        if state.step % cfg.log_freq == 0:
            delta = timer() - t0

            gpu_info = gpu_monitor.get_stats()
            agg_gpu_info = gpu_monitor.aggregate_gpu_info(gpu_info)
            avg_loss, max_loss = np.mean(losses).item(), max(losses)
            if aux_losses is not None and len(aux_losses) > 0:
                avg_aux_loss, max_aux_loss = np.mean(aux_losses).item(), max(aux_losses)
            else:
                avg_aux_loss, max_aux_loss = None, None
            avg_gnorm, max_gnorm = np.mean(grad_norms).item(), max(grad_norms)
            wps = window_real_tokens / cfg.slurm.world_size / delta
            positions_per_s = last_npos * cfg.data_parallel_size / cfg.slurm.world_size / delta

            # agg across gpus
            global_avg_loss = reduce_scalar(avg_loss, op='mean')
            global_max_loss = reduce_scalar(max_loss, op='max')
            if avg_aux_loss is not None:
                global_avg_aux_loss = reduce_scalar(avg_aux_loss, op='mean')
                global_max_aux_loss = reduce_scalar(max_aux_loss, op='max')
            else:
                global_avg_aux_loss = None
                global_max_aux_loss = None

            aux_info = f"aux loss: {avg_aux_loss:.3f} ({max_aux_loss:.3f}), " if avg_aux_loss is not None else ""
            global_aux_info = f"aux loss: {global_avg_aux_loss:.3f} ({global_max_aux_loss:.3f}), " if avg_aux_loss is not None else ""
            scale_info = f"scale: {state.scale}, " if cfg.loss_rescaling else ""
            logging_info = (
                f"step: {state.step:7d} ({100 * state.step / cfg.steps:.1f}%), "
                f"lr: {curr_lr:.2e}, "
                f"batch size: {global_batch_size} ({cfg.batch_size}x{grad_accum_steps}), "
                f"tokens: {n_tokens:.1f}B, "
                f"loss: {avg_loss:.3f} ({max_loss:.3f}), "
                f"{aux_info}"
                f"gnorm: {avg_gnorm:.3f} ({max_gnorm:.3f}), "
                f"gpu usage: {gpu_info['gpu_usage']:5.1f}%, "
                f"gpu mem: {gpu_info['used_memory_gb']:.1f}GB, "
                f"{scale_info}"
                f"t: {delta:.2f}s, "
                f"wps: {wps:.0f}, "
                f"pos/s: {positions_per_s:.0f}, "
                f" || "
                f"llm loss: {global_avg_loss:.3f} ({global_max_loss:.3f}), "
                f"{global_aux_info}"
                f"alloc_retries: {agg_gpu_info['gpus/num_alloc_retries_MAX']}"
            )
            if cfg.iter_multi.packing_type == "best_fit":
                padding_ratio = reduce_scalar(np.mean(padding_ratios).item(), op='mean')
                truncation_ratio = reduce_scalar(np.mean(truncation_ratios).item(), op='mean')
                logging_info += (
                    f", padding ratio: {padding_ratio * 100:.3f}% ({cfg.seq_len}), "
                    f"truncation ratio: {truncation_ratio * 100:.3f}% ({global_batch_size})"
                )
            else:
                padding_ratio, truncation_ratio = None, None

            metrics = {
                "step": state.step,
                "lr": curr_lr,
                "step_time": delta,
                "wps": wps,
                "total_train_token": total_train_token,
                "positions_per_s": positions_per_s,
                "total_train_positions": total_train_positions,
                "loss": global_avg_loss,
                "loss (max)": global_max_loss,
                "gnorm": avg_gnorm,
                "gnorm (max)": max_gnorm,
                "gpu_usage": gpu_info["gpu_usage"],
                "gpu_mem_gb": gpu_info["used_memory_gb"],
                "alloc_retries": agg_gpu_info["gpus/num_alloc_retries_MAX"],
            }
            if cfg.iter_multi.packing_type == "best_fit":
                metrics.update({
                    "padding ratio": padding_ratio,
                    "truncation ratio": truncation_ratio,
                })
            if global_avg_aux_loss is not None:
                metrics.update({
                    "aux loss": global_avg_aux_loss,
                    "aux loss (max)": global_max_aux_loss,
                })
            if bbq_metric_buffers:
                bbq_metrics = {
                    key: reduce_scalar(_mean_metric(values), op='mean')
                    for key, values in bbq_metric_buffers.items()
                }
                _finalize_acceptance_proxy_metrics(
                    bbq_metrics,
                    cfg.blockdiff.block_size,
                    cfg.blockdiff.previous_block_size,
                )
                recall16_sum = bbq_metrics.pop("_recall_at_16_sum")
                recall16_count = bbq_metrics.pop("_recall_at_16_count")
                bbq_metrics["recall_at_16"] = (
                    recall16_sum / recall16_count if recall16_count > 0 else 0.0
                )
                metrics.update(bbq_metrics)
                logging_info += (
                    f", bbq tv: {bbq_metrics.get('tv_loss', 0.0):.4f}, "
                    f"recall@16: {bbq_metrics['recall_at_16']:.4f}, "
                    f"seq_len: {bbq_metrics.get('forward_seq_len', 0.0):.0f}"
                )
                if "confidence_loss" in bbq_metrics:
                    logging_info += (
                        f", conf: {bbq_metrics['confidence_loss']:.4f}, "
                        f"conf_err: {bbq_metrics['confidence_abs_error']:.4f}"
                    )
            logger.info(logging_info)
            mloggers["train"].log(metrics, state.step)
            mloggers["cluster_checks"].log(agg_gpu_info, state.step)
            timings.logging += timer() - s_logging
            s_logging = timer()  # update logging time
            mloggers["timings"].log(timings.get_stats(), state.step)

            checkpointer.check_ok()  # check if background checkpointing is ok

            last_npos = 0
            window_real_tokens = 0
            losses.clear()
            if aux_losses is not None:
                aux_losses.clear()
            grad_norms.clear()
            padding_ratios.clear()
            truncation_ratios.clear()
            bbq_metric_buffers.clear()
            t0 = timer()

        if (
            benchmark_stop_after_steps
            and state.step >= benchmark_stop_after_steps
        ):
            logger.info(
                "Benchmark stop reached at step %d (configured training steps: %d).",
                state.step,
                cfg.steps,
            )
            break

        # checkpoint
        s_checkpointing = timer()
        timings.logging += s_checkpointing - s_logging

        if explicit_checkpoint_steps:
            should_checkpoint = state.step in explicit_checkpoint_steps
        else:
            should_checkpoint = cfg.dump_freq > 0 and (
                state.step % cfg.dump_freq == 0 or state.step == cfg.steps
            )
        should_eval = cfg.eval_freq > 0 and (state.step % cfg.eval_freq == 0 or state.step == cfg.steps)

        if should_checkpoint:
            torch.cuda.empty_cache()
            sharded_model_state = get_model_state(model, full_state=False)
            optim_state, training_state = get_optim_state(
                model, optimizer, cfg.dcp_for_optimizer, scheduler, state, data_iterator, timings
            )

            checkpointer.save_latest_checkpoint(
                model_state=sharded_model_state,
                optimizer_state=optim_state if cfg.save_optimizer_state else None,
                training_state=training_state,
                step=state.step,
            )
            t0 = timer()

        # evaluation
        s_eval = timer()
        timings.checkpointing += s_eval - s_checkpointing

        if should_eval:
            checkpointer.wait_for_all()
            if cfg.async_eval_ngpus > 0:
                if cfg.slurm.is_master:
                    from xllm.eval.launch_eval import launch_async_eval
                    launch_async_eval(cfg=cfg, step=state.step)
            else:
                from xllm.eval.launch_eval import launch_sync_eval
                model.eval()
                scores = launch_sync_eval(cfg, model, tokenizer, step=state.step)
                logger.info(f"ALL RESULTS: {scores}")
                mloggers["eval"].log(scores, state.step)
                model.train()

            t0 = timer()

        timings.eval += timer() - s_eval

    # end of training
    logger.info(
        "Reached %d steps (configured training steps: %d).",
        state.step,
        cfg.steps,
    )
    data_iterator.close()
    checkpointer.close()
    for mlogger in mloggers.values():
        mlogger.close()
    torch.distributed.destroy_process_group()


def cli_main() -> None:
    """Command-line entry point: build the config from the CLI and train."""
    initialize_logger()
    _rewrite_legacy_cli_args()
    logger.info("Done setting logger.")
    setup_env()
    log_host()
    logger.info("Done setting env.")

    cfg = BBQXLLMTrainerConf(
        tokenizer=TokenizerConf(),
        slurm=SlurmConf(),
        model=ModelConf(),
        optim=OptimConf(),
        valid=ValidConf(),
        diffusion=DiffusionConf(),
        blockdiff=BBQXLLMBlockDiffConf(),
        iter_type="arrow",
        iter_jsonl=SingleJSONLIteratorConfig(),
        iter_multi=MultiJSONLIteratorConfig(),
        iter_arrow=ArrowIteratorConfig(),
        iter_rollout_jsonl=RolloutJSONLIteratorConfig(),
        iter_multi_rollout_jsonl=MultiRolloutJSONLIteratorConfig(),
    )
    cfg = cfg_from_cli(cfg)
    # The multi-span objective always uses the frozen base model as the clean
    # teacher and applies LoRA only to supervised tokens on the noisy branch.
    # Keep this invariant even if a caller passes the opposite CLI value.
    cfg.blockdiff.kl_teacher_base_model = True
    logger.info(
        "Using full-sequence multi-span layout: [noisy sequence | clean sequence] "
        "with kl_teacher_base_model=true"
    )
    main(cfg)
