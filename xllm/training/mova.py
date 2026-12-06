"""Block-diffusion LoRA trainer for the MoE K2-Horizon bases (MoVA-36B-A4B, 375B-A23B), on the native xLLM sharded-LoRA path.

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

The command-line entry points are ``train_mova.py`` and ``train_k2h375b.py`` at the
repository root.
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
import random
import statistics
import sys
import numpy as np
import torch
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
    ASYNC_CHECKPOINTING_UNSUPPORTED,
    get_latest_checkpoint_paths_for_sharded_states,
    get_last_restart_step,
    make_checkpointer,
    count_training_state_files,
    sharded_optim_name,
    torch_save_optimizer_layout_mismatch,
)
from xllm.data.iterator.base import Batch, DataIterator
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
from xllm.lora_checkpoint import (
    base_checkpoint_load_state_for_lora as _base_checkpoint_load_state_for_lora,
    checkpoint_state_dict_keys as _checkpoint_state_dict_keys,
    is_adapter_key,
    load_base_model_weights,
    restrict_state_dict_to_checkpoint as _restrict_state_dict_to_checkpoint,
)
from xllm.cluster_check import check_cluster
from xllm.utils import get_master_rank_in_replicated_group
from xllm.lora_state_dict import get_lora_sharded_model_state
from xllm.step_profiler import StepProfiler
from xllm.data.iterator.prefetch import PrefetchIterator, to_device as prefetch_to_device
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
)
from xllm.models import build_model
import xllm.models.transformer as xllm_transformer
import xllm.modules.multihead_attention as multihead_attention
from xllm.modules.multihead_attention import HybridFlashFlexMask
from xllm.modules.moe.router import TopKRouter, RouterKLContext, use_router_kl_context
from xllm.modules.context_parallel import gather_copy_context_parallel_region
from xllm.lora_sharded import apply_lora as apply_sharded_lora
from xllm.lora_sharded import disable_lora
from xllm.lora_sharded import sum_tp_replicated_lora_grads
from xllm.lora_sharded import check_tp_replicated_lora_params
from xllm.modules.model_parallel import (
    vocab_parallel_total_variation as _vocab_parallel_total_variation,
)
from xllm.optim import build_optimizer, rescale_grads
from xllm.monitor import GPUMonitor, Timings
from xllm.metrics import MetricLogger, build_mlogger
from xllm.run_resources import RunResources, ensure_no_checkpoint_artifacts
from xllm.configuration import Config, cfg_from_cli
try:
    import wandb
    has_wandb = True
except:
    has_wandb = False

logger = getLogger()

IGNORE_INDEX = -100
FLEX_TILE = 128
SEQ_BUCKET = int(os.environ.get("MOVA_SEQ_BUCKET", "2048"))
"""Length quantum for compiled attention shapes.

Every distinct (query length, key length) pair costs a torch.compile of the
FlexAttention kernel. The multi-span layout rounds each row up to this bucket
to size ``total_len``, and the hybrid path rounds its noisy-query length
(``split_len``) the same way, so a 16384-token run sees at most 8 shapes of
each instead of one per 128-token tile. It is a multiple of FLEX_TILE.
"""

# Entry points that reuse this trainer for a non-MoVA model (e.g.
# train_k2h375b.py) set REQUIRE_MOVA_VALUES=False and install a model-specific
# MODEL_CONFIG_CHECK(cfg), called once before the tokenizer and model are built.
# The defaults keep the MoVA behaviour unchanged.
REQUIRE_MOVA_VALUES = True
MODEL_CONFIG_CHECK = None
# Entry points whose checkpoint has a padded embedding/LM-head (e.g. Qwen3:
# 151936 rows for a 151669-token tokenizer) set this to the checkpoint's row
# count. None keeps the historical behaviour (model vocab = tokenizer size).
# Noise tokens are still drawn from the tokenizer vocabulary only.
MODEL_VOCAB_SIZE = None

# Keep the production trainer and xllm.lora implementation untouched. This
# copied entrypoint opts the Transformer constructor into the experimental
# A-column/B-row LoRA implementation before build_model instantiates it.
xllm_transformer.apply_lora = apply_sharded_lora


@dataclass
class MoVAXLLMBlockDiffConf(Config):
    """Block-diffusion options that are consumed by this native xLLM MoVA trainer."""

    enabled: bool = True
    block_size: int = 8
    block_size_choices: str = ""
    block_size_choice_seed: int = 42
    block_size_schedule: str = "balanced"
    reset_optimizer_each_stage: bool = False
    previous_block_size: int = 0
    # Legacy no-op fields kept for old launch scripts/configs. This trainer is
    # TV-only; non-default CE/KL settings are rejected at loss construction.
    ce_alpha: float = 0.0
    loss_auto_balance: bool = False
    ce_alpha_scale: float = 0.0
    tv_loss_weight: float = 1.0
    router_kl_weight: float = 0.0
    router_kl_temperature: float = 1.0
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
    hybrid_flash_flex_attention: bool = False
    compile_flex_attention: bool = False
    separate_full_blocks: bool = False
    noise: str = "uniform"
    noise_iteration_offset: int = 0
    mask_token_id: int = 151669
    profile_cuda_every_steps: int = 0
    # Bound the caching allocator's reserved pool. Without this, `reserved`
    # ratchets to the running max of every tensor shape the data has produced
    # while `allocated` stays flat -- many GiB of entirely reclaimable slack at
    # seq_len 16384.
    # 0 disables it and preserves the previous behaviour.
    empty_cache_freq: int = 0
    fixed_padded_seq_len: int = 0
    freeze_router_bias: bool = True
    # Compile the hybrid FlexAttention kernel for every (total_len, split_len)
    # shape the run can produce before the first step, so a restart does not
    # stall the job on one rank compiling a new shape mid-training while the
    # others wait at the next collective.
    precompile_flex_shapes: bool = False
    # Context trimming: a noisy (draft) query at position p only attends to clean/prompt keys at
    # positions >= p - draft_window (the inference-side FA3 window_size=(W, 0) of the draft).
    # Noisy-to-noisy attention inside a block and the clean stream are unchanged. 0 = off.
    draft_window: int = 0

    def __post_init__(self):
        assert self.block_size > 0
        block_sizes = parse_block_size_choices(self.block_size_choices)
        minimum_block_size = min(block_sizes) if block_sizes else self.block_size
        assert 0 <= self.previous_block_size < minimum_block_size
        assert self.block_size_schedule in ("balanced", "staged")
        if self.precompile_flex_shapes and not (
            self.hybrid_flash_flex_attention and self.compile_flex_attention
        ):
            logger.warning(
                "blockdiff.precompile_flex_shapes only warms the hybrid compiled FlexAttention "
                "path; it is a no-op unless hybrid_flash_flex_attention and "
                "compile_flex_attention are both enabled."
            )
        assert self.ce_target == "label"
        assert self.alpha_balance_kl in ("active", "forward", "backward", "sum")
        assert self.forward_kl_weight >= 0.0
        assert self.backward_kl_weight >= 0.0
        assert self.tv_loss_weight >= 0.0
        assert self.router_kl_weight >= 0.0
        assert self.router_kl_temperature > 0.0
        assert self.kl_top_k >= 0
        assert self.noise in ("uniform", "masking")
        assert self.noise_iteration_offset >= 0
        assert self.profile_cuda_every_steps >= 0
        assert self.draft_window >= 0


def freeze_teacher_router_bias(model) -> int:
    """Freeze non-parameter routing state without changing forward routing.

    requires_grad=False does not freeze buffers. TopKRouting otherwise updates
    its bias inside backward, changing the supposedly frozen clean teacher.
    Keep the checkpoint bias for expert selection, but disable its updates.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, TopKRouter) and module.bias is not None:
            if module.weight.requires_grad:
                raise ValueError('Frozen teacher routing requires frozen router weights')
            module.bias_update_rate = 0.0
            count += 1
    return count


class CUDAStageTimer:
    """Sample asynchronous CUDA stages and synchronize only when requested."""

    def __init__(self):
        self.events: Dict[str, torch.cuda.Event] = {}
        self.cpu_ms: Dict[str, float] = {}

    def mark(self, name: str) -> None:
        if name in self.events:
            raise ValueError(f"Duplicate CUDA timing mark: {name}")
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[name] = event

    def add_cpu_ms(self, name: str, elapsed_ms: float) -> None:
        self.cpu_ms[name] = float(elapsed_ms)

    def finish(self) -> Dict[str, float]:
        required = (
            "start",
            "packed",
            "mask_ready",
            "model_done",
            "hidden_gathered",
            "loss_done",
            "backward_start",
            "backward_done",
        )
        missing = [name for name in required if name not in self.events]
        if missing:
            raise RuntimeError(f"Missing CUDA timing marks: {missing}")
        self.events["backward_done"].synchronize()

        def elapsed(start: str, end: str) -> float:
            return float(self.events[start].elapsed_time(self.events[end]))

        metrics = {
            "profile_pack_cuda_ms_max": elapsed("start", "packed"),
            "profile_mask_cuda_ms_max": elapsed("packed", "mask_ready"),
            "profile_model_forward_ms_max": elapsed("mask_ready", "model_done"),
            "profile_hidden_gather_ms_max": elapsed("model_done", "hidden_gathered"),
            "profile_output_loss_ms_max": elapsed("hidden_gathered", "loss_done"),
            "profile_forward_total_ms_max": elapsed("start", "backward_start"),
            "profile_backward_ms_max": elapsed("backward_start", "backward_done"),
        }
        metrics.update(self.cpu_ms)
        return metrics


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
    """Return completed optimizer steps where later staged phases begin."""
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
    """Map a global optimizer step to the current phase-local scheduler step.

    A phase reset runs at the start of the next training-loop iteration.  A
    checkpoint written exactly on a boundary therefore still contains the
    previous phase's scheduler state, so only earlier boundaries contribute
    to the offset.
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
class MoVAXLLMTrainerConf(TrainerConf):
    """Current xLLM runtime plus the proven multi-span diffusion controls."""

    blockdiff: MoVAXLLMBlockDiffConf
    gradient_accumulation_steps: int = 1
    optimizer_global_batch_size: Optional[int] = None
    run_until_step: Optional[int] = None
    step_timing_freq: int = 0
    disable_checkpointing: bool = False
    resume_from_checkpoint: bool = True
    data_position_checkpoint_dir: str = ""
    checkpoint_steps: str = ""
    base_model_load_optimizer: bool = False
    save_optimizer_state: bool = True
    reset_optimizer_on_mismatch: bool = False
    wandb_name: Optional[str] = None
    arrow_shuffle_shards: bool = False
    arrow_shuffle_seed: int = 42
    checkpoint_interval_seconds: float = 0.0
    checkpoint_calibration_steps: int = 20

    def __post_init__(self):
        super().__post_init__()
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.optimizer_global_batch_size is not None and self.optimizer_global_batch_size <= 0:
            raise ValueError("optimizer_global_batch_size must be positive")
        if self.run_until_step is not None and not 0 < self.run_until_step <= self.steps:
            raise ValueError("run_until_step must be within the training horizon")
        if self.step_timing_freq < 0:
            raise ValueError("step_timing_freq must be non-negative")
        if not self.blockdiff.enabled:
            raise ValueError("The MoVA multi-span trainer requires blockdiff.enabled=true")
        if self.checkpoint_interval_seconds < 0 or self.checkpoint_calibration_steps <= 5:
            raise ValueError("Invalid automatic checkpoint interval configuration")
        if self.async_checkpointing:
            raise ValueError(ASYNC_CHECKPOINTING_UNSUPPORTED)


class ReplayMicrobatchIterator(DataIterator):
    """Split one replay optimizer batch into deterministic local microbatches."""

    def __init__(self, iterator: DataIterator, microbatch_size: int):
        if microbatch_size <= 0:
            raise ValueError("microbatch_size must be positive")
        self.iterator = iterator
        self.microbatch_size = int(microbatch_size)
        self.pending: Optional[Batch] = None
        self.offset = 0
        self.src_names = getattr(iterator, "src_names", None)

    def __iter__(self):
        return self

    def __next__(self) -> Batch:
        if self.pending is None:
            self.pending = next(self.iterator)
            self.offset = 0
            if len(self.pending.x) % self.microbatch_size != 0:
                raise ValueError(
                    f"Replay local batch {len(self.pending.x)} is not divisible by "
                    f"microbatch_size={self.microbatch_size}"
                )
        assert self.pending is not None
        start = self.offset
        end = start + self.microbatch_size
        batch = self.pending
        result = Batch(
            x=batch.x[start:end],
            y=batch.y[start:end],
            mask=None if batch.mask is None else batch.mask[start:end],
            src_names=None if batch.src_names is None else batch.src_names[start:end],
            padding_ratio=batch.padding_ratio,
            truncation_ratio=batch.truncation_ratio,
        )
        self.offset = end
        if self.offset == len(batch.x):
            self.pending = None
            self.offset = 0
        return result

    def get_position(self):
        if self.pending is not None:
            raise RuntimeError("Replay position is only stable at optimizer-step boundaries")
        return self.iterator.get_position()

    def set_position(self, position):
        self.pending = None
        self.offset = 0
        return self.iterator.set_position(position)

    def close(self):
        return self.iterator.close()


def build_mova_training_iterator(tokenizer, cfg: MoVAXLLMTrainerConf) -> DataIterator:
    if cfg.iter_type == "arrow":
        from xllm.data.iterator.mova_arrow import MoVAArrowIterator
        return MoVAArrowIterator(
            cfg.data, cfg.batch_size, cfg.seq_len, tokenizer.vocab_size,
            rank=cfg.data_parallel_rank, world_size=cfg.data_parallel_size,
            shuffle_seed=cfg.arrow_shuffle_seed,
            shuffle_shards=cfg.arrow_shuffle_shards,
        )
    if cfg.iter_type != "replay" or cfg.gradient_accumulation_steps == 1:
        return build_training_iterator(tokenizer, cfg)
    from xllm.data.iterator.replay import ReplayDataIterator

    replay_local_batch = cfg.batch_size * cfg.gradient_accumulation_steps
    replay = ReplayDataIterator(
        archive_dir=cfg.data,
        data_parallel_rank=cfg.data_parallel_rank,
        data_parallel_size=cfg.data_parallel_size,
        local_batch_size=replay_local_batch,
        seq_len=cfg.seq_len,
        global_batch_size=int(cfg.optimizer_global_batch_size),
        model_parallel_size=cfg.model_parallel_size,
    )
    return ReplayMicrobatchIterator(replay, cfg.batch_size)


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


def log_lora_layout(model) -> None:
    """Log the adapter layout and check that only adapter tensors are trainable.

    ``lora_summary`` (applied/skipped layers, adapter parameter count per TP
    rank) is otherwise never printed. The trainable census is per rank and
    counts FSDP-sharded elements, so it is a local view; the name check is
    what matters: any trainable tensor without "lora" in its name would be a
    base weight that silently trains (e.g. a skipped layer left unfrozen).
    """
    summary = getattr(model, "lora_summary", None)
    if summary is None:  # unwrap one wrapper level if attribute lookups are not forwarded
        summary = getattr(getattr(model, "module", None), "lora_summary", None)
    logger.info("lora_summary: %s", json.dumps(summary, sort_keys=True))
    trainable = [(name, param.numel()) for name, param in model.named_parameters() if param.requires_grad]
    non_lora = [name for name, _ in trainable if "lora" not in name.lower()]
    logger.info(
        "trainable_census: tensors=%d local_numel=%d non_lora_tensors=%d first_non_lora=%s",
        len(trainable),
        sum(numel for _, numel in trainable),
        len(non_lora),
        non_lora[:5],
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


def restore_data_position_only(cfg: MoVAXLLMTrainerConf, data_iterator: DataIterator) -> Optional[int]:
    """Reject the old Arrow-only continuation option on this replay-first port."""

    checkpoint_value = cfg.data_position_checkpoint_dir
    if not checkpoint_value:
        return None
    raise ValueError(
        "data_position_checkpoint_dir is not supported in this replay-first MoVA port; "
        "use the replay archive position stored by ordinary checkpoint resume"
    )


def _lora_only_state_for_save(model_state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the frozen base tensors from a LoRA checkpoint.

    The base weights are already on disk at cfg.model_path_dir / MOVA_BASE_MODEL_DIR
    and are reloaded on resume, so writing them into every run checkpoint is pure
    duplication, and it is almost all of a LoRA checkpoint's size. Staging that much
    through host RAM is what makes the dump fail.

    Uses the same key predicate as the load-side ``_base_checkpoint_load_state_for_lora``,
    which already handles a LoRA-only checkpoint by skipping base-key aliasing. If the
    model exposes no LoRA keys at all the dict is returned untouched, so dense runs
    keep their current behaviour instead of writing an empty checkpoint.
    """
    if not any(".lora_" in key or ".lora_dropout" in key for key in model_state_dict):
        logger.warning(
            "save_base_weights=false but no LoRA keys found; "
            "writing the full state dict instead of an empty checkpoint."
        )
        return model_state_dict
    kept = {
        key: value
        for key, value in model_state_dict.items()
        if is_adapter_key(key)  # LoRA tensors and the rectifier, if any
    }
    dropped_bytes = sum(
        v.numel() * v.element_size()
        for k, v in model_state_dict.items()
        if k not in kept and isinstance(v, torch.Tensor)
    )
    kept_bytes = sum(
        v.numel() * v.element_size() for v in kept.values() if isinstance(v, torch.Tensor)
    )
    logger.info(
        "Saving LoRA-only checkpoint: %d/%d tensors, %.2f GiB kept, %.2f GiB dropped.",
        len(kept),
        len(model_state_dict),
        kept_bytes / 2**30,
        dropped_bytes / 2**30,
    )
    return kept


def _load_base_model_weights(model, cfg) -> Optional[Path]:
    """Load the frozen base weights from cfg.base_model_dir into ``model``.

    Used for a fresh start and, before the run checkpoint, when resuming from a
    LoRA-only checkpoint. Returns the base optimizer path for the caller to use
    or ignore.
    """
    return load_base_model_weights(
        model, cfg.base_model_dir, cfg.slurm.global_rank, cfg.fully_sharded_size, cfg.dcp_for_optimizer
    )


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


def _validate_tv_only_loss_config(bd_cfg) -> float:
    tv_loss_weight = float(getattr(bd_cfg, "tv_loss_weight", 0.0))
    unsupported = []
    if str(getattr(bd_cfg, "tv_loss_type", "uniform")).strip().lower() != "uniform":
        unsupported.append("blockdiff.tv_loss_type (MoVA supports uniform TV only)")
    if tv_loss_weight <= 0.0:
        unsupported.append(f"blockdiff.tv_loss_weight={tv_loss_weight}")
    if float(getattr(bd_cfg, "forward_kl_weight", 0.0)) != 0.0:
        unsupported.append(
            f"blockdiff.forward_kl_weight={float(getattr(bd_cfg, 'forward_kl_weight'))}"
        )
    if float(getattr(bd_cfg, "backward_kl_weight", 0.0)) != 0.0:
        unsupported.append(
            f"blockdiff.backward_kl_weight={float(getattr(bd_cfg, 'backward_kl_weight'))}"
        )
    if float(getattr(bd_cfg, "kl_position_weight_gamma", 0.0)) != 0.0:
        unsupported.append(
            "blockdiff.kl_position_weight_gamma="
            f"{float(getattr(bd_cfg, 'kl_position_weight_gamma'))}"
        )
    if int(getattr(bd_cfg, "kl_top_k", 0) or 0) != 0:
        unsupported.append(f"blockdiff.kl_top_k={int(getattr(bd_cfg, 'kl_top_k'))}")
    if bool(getattr(bd_cfg, "loss_auto_balance", False)):
        unsupported.append("blockdiff.loss_auto_balance=true")
    if float(getattr(bd_cfg, "ce_alpha", 0.0)) != 0.0:
        unsupported.append(f"blockdiff.ce_alpha={float(getattr(bd_cfg, 'ce_alpha'))}")
    if float(getattr(bd_cfg, "ce_alpha_scale", 0.0)) != 0.0:
        unsupported.append(
            f"blockdiff.ce_alpha_scale={float(getattr(bd_cfg, 'ce_alpha_scale'))}"
        )
    if str(getattr(bd_cfg, "ce_target", "label")) != "label":
        unsupported.append(f"blockdiff.ce_target={getattr(bd_cfg, 'ce_target')!r}")
    if str(getattr(bd_cfg, "alpha_balance_kl", "active")) != "active":
        unsupported.append(
            f"blockdiff.alpha_balance_kl={getattr(bd_cfg, 'alpha_balance_kl')!r}"
        )
    if unsupported:
        raise ValueError(
            "Unsupported MoVA loss settings: "
            + ", ".join(unsupported)
        )
    return tv_loss_weight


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


def replay_next_token_to_multispan_labels(
    x: torch.Tensor,
    y: torch.Tensor,
    token_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Convert xLLM's next-token replay contract into input-aligned labels.

    Replay stores ``y[:, :-1] == x[:, 1:]`` and a mask over predictions.
    Multi-span corruption is aligned to input tokens, so prediction ``i``
    supervises/corrupts input token ``i + 1``.
    """
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"x and y must have identical [B, L] shapes, got {x.shape} and {y.shape}")
    if token_mask is None:
        if torch.any(y == IGNORE_INDEX):
            return y
        raise ValueError(
            "MoVA multi-span replay requires token_mask, or pre-aligned labels containing -100"
        )
    if token_mask.shape != x.shape:
        raise ValueError(f"token_mask shape {token_mask.shape} != token shape {x.shape}")

    active = token_mask[:, :-1].to(dtype=torch.bool) & (x[:, 1:] >= 0)
    if torch.any(y[:, :-1][active] != x[:, 1:][active]):
        raise ValueError("Replay violates y[:, :-1] == x[:, 1:] on supervised tokens")
    labels = torch.full_like(y, IGNORE_INDEX)
    labels[:, 1:] = torch.where(
        active,
        x[:, 1:],
        torch.full_like(x[:, 1:], IGNORE_INDEX),
    )
    return labels


def arrow_input_aligned_labels(x, y, token_mask):
    """Arrow labels already refer to the same input token; never shift again."""
    active = y != IGNORE_INDEX
    if x.shape != y.shape or torch.any(x[active] != y[active]):
        raise ValueError("Arrow labels must match input IDs at supervised positions")
    return y


def prepare_supervision_labels(x, y, token_mask, *, input_aligned: bool = False):
    """Labels aligned to the input tokens, which the multi-span layout corrupts and supervises.

    Arrow shards already store input-aligned labels (``input_aligned=True``, used when
    ``iter_type == "arrow"``); the JSONL replay iterators store next-token labels.
    """
    if input_aligned:
        return arrow_input_aligned_labels(x, y, token_mask)
    return replay_next_token_to_multispan_labels(x, y, token_mask)


def multispan_total_len(max_row_len, sequence_len, bd_cfg, pad_multiple):
    """``total_len`` of the full-sequence multi-span layout for a longest row.

    Each row's shape is its content length rounded up to SEQ_BUCKET; the
    noisy+clean concatenation doubles it and pads to ``pad_multiple``. A fixed
    padded length replaces the bucketed shape entirely (its validity against
    the content is checked by the batch builder).
    """
    fixed_len = int(getattr(bd_cfg, "fixed_padded_seq_len", 0) or 0)
    if fixed_len:
        return 2 * fixed_len
    shape_len = round_up_to_multiple(min(int(max_row_len), int(sequence_len)), SEQ_BUCKET)
    return round_up_to_multiple(2 * shape_len, int(pad_multiple))


def hybrid_split_len(row_lengths, total_len: int, fixed_padded_seq_len: int = 0,
                     bucket: int = SEQ_BUCKET) -> int:
    """Noisy-query length for a ragged hybrid Flash+Flex batch.

    The flex call only needs every row's noisy span (n tokens) inside the
    first ``split_len`` queries, and the clean half of each row (2n tokens in
    total) inside ``total_len``. Rounding the longest row up to ``bucket``
    instead of the 128-token tile keeps the number of compiled query lengths
    small; the result is capped at ``total_len // 2``, which always covers the
    longest row because each row's noisy+clean span fits in ``total_len``.
    """
    longest = max(int(n) for n in row_lengths)
    total_len = int(total_len)
    if longest <= 0 or 2 * longest > total_len:
        raise ValueError(f"Invalid hybrid row lengths {tuple(row_lengths)} for total_len={total_len}")
    if fixed_padded_seq_len:
        split_len = int(fixed_padded_seq_len)
    else:
        split_len = min(round_up_to_multiple(longest, bucket), total_len // 2)
    if not longest <= split_len <= total_len:
        raise ValueError(f"split_len={split_len} cannot hold rows of length {longest}")
    return split_len


def hybrid_attention_split(row_lengths, total_len: int, fixed_padded_seq_len: int = 0):
    """``(split_len, ragged_row_lengths)`` for one hybrid Flash+Flex batch.

    A batch whose rows all fill half of total_len splits there and runs one
    dense causal flash call for the clean half (ragged_row_lengths is None).
    Any other batch is ragged and uses hybrid_split_len.
    """
    row_lengths = tuple(int(n) for n in row_lengths)
    uniform_split = int(total_len) // 2
    if all(n == uniform_split for n in row_lengths):
        return uniform_split, None
    return hybrid_split_len(row_lengths, total_len, fixed_padded_seq_len), row_lengths


def flex_warmup_shapes(seq_len: int, bd_cfg, pad_multiple: int) -> List[Tuple[int, int, int]]:
    """Every hybrid (total_len, split_len) pair a run can produce.

    Returns sorted ``(total_len, split_len, row_len)`` triples, where row_len
    is a row length that produces the pair (used to build a representative
    mask). A batch whose rows all fill half of total_len takes the uniform
    split (total_len // 2); any other batch takes hybrid_split_len of its
    longest row. Every longest-row length from 1 to seq_len is enumerated, so
    the set is exact for any padding rule rather than assuming bucket
    alignment. Returns [] when the layout has no closed-form total_len.
    """
    fixed = int(getattr(bd_cfg, "fixed_padded_seq_len", 0) or 0)
    shapes: Dict[Tuple[int, int], int] = {}
    for longest in range(1, int(seq_len) + 1):
        total_len = multispan_total_len(longest, int(seq_len), bd_cfg, int(pad_multiple))
        if total_len is None:
            return []
        total_len = int(total_len)
        # A batch with longest row `longest` is either uniform (every row equal
        # to it, possible only when it fills half of total_len) or ragged.
        if 2 * longest == total_len:
            shapes.setdefault((total_len, longest), longest)
        shapes.setdefault((total_len, hybrid_split_len((longest,), total_len, fixed)), longest)
    return sorted((total, split, row) for (total, split), row in shapes.items())


def warm_flex_shape(total_len, split_len, row_len, head_shapes, bsz, block_size, bd_cfg,
                    dtype, device, attention_fn) -> None:
    """One forward+backward of the hybrid noisy-query flex call at one shape.

    Builds the BlockMask with the trainer's builder and options, and feeds
    contiguous [B, H, L, D] tensors, matching what _InnerAttention passes.
    """
    lengths = torch.full((bsz,), int(row_len), dtype=torch.long, device=device)
    noisy_block_mask = build_block_diff_mask(
        torch.zeros_like(lengths),
        lengths,
        int(block_size),
        int(total_len),
        bsz,
        device,
        sparse=bool(getattr(bd_cfg, "sparse_block_mask", True)),
        q_start=0,
        q_len=int(split_len),
        kv_start=0,
        kv_len=int(total_len),
        separate_full_blocks=bool(getattr(bd_cfg, "separate_full_blocks", False)),
        draft_window=int(getattr(bd_cfg, "draft_window", 0)),
    )
    for n_heads, head_dim, scale in head_shapes:
        q = torch.full((bsz, n_heads, int(split_len), head_dim), 0.01, dtype=dtype,
                       device=device, requires_grad=True)
        k = torch.full((bsz, n_heads, int(total_len), head_dim), 0.01, dtype=dtype,
                       device=device, requires_grad=True)
        v = torch.full_like(k, 0.01).requires_grad_(True)
        out = attention_fn(q, k, v, block_mask=noisy_block_mask, scale=scale)
        out.float().sum().backward()
        del q, k, v, out


def precompile_flex_attention(model, cfg, optimizer_step: int) -> int:
    """Compile the hybrid FlexAttention kernel for every reachable shape.

    Runs the same compiled entry point the model uses on dummy tensors, with
    BlockMasks from the trainer's own builder at the current block size,
    forward and backward. It touches no collective, data iterator, optimizer,
    scheduler or RNG state (inputs are filled deterministically). Returns the
    number of shapes warmed; failures are logged and leave training to compile
    lazily as before.
    """
    bd_cfg = cfg.blockdiff
    if not getattr(bd_cfg, "precompile_flex_shapes", False):
        return 0
    if not (bd_cfg.hybrid_flash_flex_attention and bd_cfg.compile_flex_attention):
        logger.info("Flex precompile skipped: hybrid compiled FlexAttention is not enabled.")
        return 0
    if multihead_attention.flex_attention is None or os.environ.get(
        "XLLM_DISABLE_COMPILED_FLEX_ATTENTION"
    ) == "1":
        logger.info("Flex precompile skipped: compiled FlexAttention is disabled.")
        return 0
    if not torch.cuda.is_available():
        logger.info("Flex precompile skipped: no CUDA device.")
        return 0
    head_shapes = sorted({
        (int(module.n_heads), int(module.head_dim), float(module.scale))
        for module in model.modules()
        if isinstance(module, multihead_attention._InnerAttention)
    })
    if not head_shapes:
        logger.info("Flex precompile skipped: no attention modules found.")
        return 0
    cp_size = int(getattr(model, "context_parallel_size", cfg.context_parallel_size))
    pad_multiple = bbq_pad_multiple(cp_size, int(getattr(model, "chunk_size", 0) or 0))
    shapes = flex_warmup_shapes(cfg.seq_len, bd_cfg, pad_multiple)
    if not shapes:
        logger.info("Flex precompile skipped: the batch layout has no closed-form total_len.")
        return 0
    block_size = select_training_block_size(bd_cfg, optimizer_step, total_steps=cfg.steps)
    dtype = get_torch_dtype(cfg.dtype) or torch.bfloat16
    device = torch.device("cuda", torch.cuda.current_device())
    bsz = int(cfg.batch_size)
    logger.info(
        f"Precompiling FlexAttention for {len(shapes)} (total_len, split_len) shapes x "
        f"{len(head_shapes)} head layouts at block_size={block_size}: "
        f"{[(t, q) for t, q, _ in shapes]}"
    )
    warmed = 0
    start = timer()
    try:
        for total_len, split_len, row_len in shapes:
            warm_flex_shape(
                total_len, split_len, row_len, head_shapes, bsz, block_size, bd_cfg,
                dtype, device, multihead_attention._run_flex_attention,
            )
            warmed += 1
        torch.cuda.synchronize()
    except Exception as exc:  # warmup must never take the run down
        logger.warning(
            f"Flex precompile stopped after {warmed}/{len(shapes)} shapes: {exc!r}; "
            "remaining shapes compile on first use."
        )
    finally:
        torch.cuda.empty_cache()
    logger.info(f"Precompiled FlexAttention for {warmed}/{len(shapes)} shapes in {timer() - start:.1f}s.")
    return warmed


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
    """Corrupt every supervised token for the full-noise MoVA objective."""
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
    """Build ``[noisy full sequence | clean full sequence]`` MoVA inputs.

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

    content_lengths = []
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
        content_lengths.append(valid_length)

    # Quantise only the SHAPE, never the content slice. valid_length is the
    # index of the first -1, so slicing to a rounded-up value would pull the
    # -1 pad ids into concat_ids and trip a device-side assert in the
    # embedding. The bucketed length drives total_len; content_lengths drives
    # every slice below.
    total_len = multispan_total_len(max(content_lengths), sequence_len, bd_cfg, pad_multiple)
    fixed_len = int(getattr(bd_cfg, "fixed_padded_seq_len", 0))
    if fixed_len:
        # A fixed length replaces the bucketed shape entirely, so it only has to
        # hold the real content: checking it against the 2048-rounded shape
        # would reject e.g. fixed_len=128 for a 4-token row.
        if fixed_len < max(content_lengths) or (2 * fixed_len) % pad_multiple:
            raise ValueError("fixed_padded_seq_len must cover valid rows and align to model tiles")
    concat_ids = x.new_zeros((batch_size, total_len))
    position_ids = x.new_zeros((batch_size, total_len))
    lora_mask = torch.zeros((batch_size, total_len), dtype=torch.bool, device=device)

    kl_noisy_flat = []
    kl_clean_flat = []
    kl_answer_pos = []

    for batch_idx in range(batch_size):
        # Exact content length: slices must stop before the -1 pad region.
        valid_length = content_lengths[batch_idx]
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
        # Keep the target positions on device. The obvious spelling of this loop
        # -- iterating nonzero() and calling .item() per element -- costs one
        # device sync per supervised token, and the profiler counted ~1491
        # aten::item calls per micro-batch. Appending the index tensor instead and
        # concatenating once at the end yields the identical sequence in the
        # identical order, so downstream output is unchanged.
        token_positions = row_target_mask.nonzero(as_tuple=False).flatten()
        kl_noisy_flat.append(token_positions + base_offset)
        kl_clean_flat.append(token_positions + (base_offset + clean_start))
        # Keep block positions aligned with the unchanged full-sequence
        # attention rule, whose blocks start at original position zero.
        kl_answer_pos.append(token_positions)

    to_long = lambda values: torch.tensor(values, dtype=torch.long, device=device)
    # kl_* are now lists of device tensors (one per row) rather than lists of
    # python ints, so they need a cat before to_long. Empty is possible when no
    # row carries a supervised token.
    cat_long = lambda parts: (
        torch.cat(parts).to(torch.long) if parts else torch.zeros(0, dtype=torch.long, device=device)
    )
    return {
        "concat_ids": concat_ids,
        "position_ids": position_ids,
        "lora_mask": lora_mask,
        "prompt_lens": torch.zeros(batch_size, dtype=torch.long, device=device),
        # answer_lens feeds HybridFlashFlexMask.row_lengths, which tells the ragged
        # FlashAttention path where each row's clean half actually begins, so it
        # must be the exact content length (matches prompt_lens == 0 routing).
        "answer_lens": to_long(content_lengths),
        "valid_sequence_lengths": to_long(content_lengths),
        "total_len": total_len,
        "kl_noisy_flat": cat_long(kl_noisy_flat),
        "kl_clean_flat": cat_long(kl_clean_flat),
        "kl_answer_pos": cat_long(kl_answer_pos),
        "target_mask": target_mask,
        "target_span_counts": span_counts,
    }


def build_dense_block_diff_mask(prompt_lens, answer_lens, block_size, total_len, device, draft_window: int = 0):
    """Build an additive dense attention mask for the diffusion layout."""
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
    noisy_prompt = kv_prompt
    noisy_clean = kv_clean & ((akc // block_size) < (aq // block_size))
    if draft_window > 0:
        noisy_prompt = noisy_prompt & ((q_idx - kv_idx) <= draft_window)
        noisy_clean = noisy_clean & ((aq - akc) <= draft_window)
    noisy_rule = (
        noisy_prompt
        | noisy_clean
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
    """Build a FlexAttention BlockMask without materializing LxL tensors."""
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

    flex_block_size = int(
        os.environ.get("MOVA_FLEX_BLOCK_SIZE", os.environ.get("BBQ_FLEX_BLOCK_SIZE", "128"))
    )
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


def make_block_diff_mask_mod(prompt_lens, answer_lens, block_size: int, *, q_start: int = 0, kv_start: int = 0,
                             draft_window: int = 0):
    """Build a FlexAttention mask_mod for noisy/clean token indices."""
    prompt_lens_t = prompt_lens
    answer_lens_t = answer_lens
    block_size = int(block_size)
    draft_window = int(draft_window)
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if draft_window < 0:
        raise ValueError(f"draft_window must be >= 0, got {draft_window}")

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
        noisy_prompt = kv_prompt
        noisy_clean = kv_clean & ((kv_clean_offset // block_size) < (q_noisy_offset // block_size))
        if draft_window > 0:
            noisy_prompt = noisy_prompt & ((q_global - kv_global) <= draft_window)
            noisy_clean = noisy_clean & ((q_noisy_offset - kv_clean_offset) <= draft_window)
        noisy_rule = (
            noisy_prompt
            | noisy_clean
            | (
                kv_noisy
                & ((kv_noisy_offset // block_size) == (q_noisy_offset // block_size))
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
    draft_window: int = 0,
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
        answer_q_start = noisy_q_start - noisy_start
        answer_q_end = noisy_q_end - noisy_start
        # With a draft window the earliest query of the tile sees nothing before
        # (its position - draft_window); later queries see even less.
        prompt_lo = max(0, noisy_q_start - draft_window) if draft_window > 0 else 0
        clean_lo = max(0, answer_q_start - draft_window) if draft_window > 0 else 0
        add_range(prompt_lo, noisy_start)
        min_diff_block = answer_q_start // block_size
        max_diff_block = (answer_q_end - 1) // block_size

        clean_end = min(answer_len, max_diff_block * block_size)
        add_range(clean_start + clean_lo, clean_start + clean_end)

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


def _kv_block_is_full_for_q_tile(
    prompt_len: int,
    answer_len: int,
    block_size: int,
    total_len: int,
    q_block: int,
    kv_block: int,
    *,
    q_start: int,
    q_len: int,
    kv_start: int,
    kv_len: int,
    flex_tile: int,
    draft_window: int = 0,
) -> bool:
    """Return whether every token pair in a candidate Flex tile is visible.

    The test is deliberately conservative. A tile that cannot be proven full
    remains partial and is still evaluated by ``mask_mod``. False negatives
    can only give up speed; they cannot change the attention mask.
    """
    q_tile_start = q_start + q_block * flex_tile
    q_tile_end = min(q_tile_start + flex_tile, q_start + q_len, total_len)
    kv_tile_start = kv_start + kv_block * flex_tile
    kv_tile_end = min(kv_tile_start + flex_tile, kv_start + kv_len, total_len)
    if q_tile_start >= q_tile_end or kv_tile_start >= kv_tile_end:
        return False

    noisy_start = prompt_len
    clean_start = prompt_len + answer_len
    pad_start = prompt_len + 2 * answer_len

    def prompt_queries_are_full(query_start: int) -> bool:
        return kv_tile_end <= noisy_start and kv_tile_end - 1 <= query_start

    def noisy_queries_are_full(query_start: int, query_end: int) -> bool:
        # Under a draft window the farthest pair (last query, first key) must be inside it.
        if kv_tile_end <= noisy_start:
            return draft_window <= 0 or (query_end - 1) - kv_tile_start <= draft_window
        if kv_tile_start >= clean_start and kv_tile_end <= pad_start:
            max_clean_block = (kv_tile_end - 1 - clean_start) // block_size
            min_query_block = (query_start - noisy_start) // block_size
            in_window = draft_window <= 0 or (
                (query_end - 1 - noisy_start) - (kv_tile_start - clean_start) <= draft_window
            )
            return max_clean_block < min_query_block and in_window
        if kv_tile_start >= noisy_start and kv_tile_end <= clean_start:
            kv_first_block = (kv_tile_start - noisy_start) // block_size
            kv_last_block = (kv_tile_end - 1 - noisy_start) // block_size
            q_first_block = (query_start - noisy_start) // block_size
            q_last_block = (query_end - 1 - noisy_start) // block_size
            return (
                kv_first_block == kv_last_block == q_first_block == q_last_block
                and kv_tile_end - 1 <= query_start
            )
        return False

    def clean_queries_are_full(query_start: int) -> bool:
        if kv_tile_end <= noisy_start:
            return True
        return (
            kv_tile_start >= clean_start
            and kv_tile_end <= pad_start
            and kv_tile_end - 1 <= query_start
        )

    query_parts = (
        (q_tile_start, min(q_tile_end, noisy_start), "prompt"),
        (max(q_tile_start, noisy_start), min(q_tile_end, clean_start), "noisy"),
        (max(q_tile_start, clean_start), min(q_tile_end, pad_start), "clean"),
        (max(q_tile_start, pad_start), q_tile_end, "pad"),
    )
    for query_part_start, query_part_end, query_kind in query_parts:
        if query_part_start >= query_part_end:
            continue
        if query_kind == "prompt":
            full = prompt_queries_are_full(query_part_start)
        elif query_kind == "noisy":
            full = noisy_queries_are_full(query_part_start, query_part_end)
        elif query_kind == "clean":
            full = clean_queries_are_full(query_part_start)
        else:
            full = (
                query_part_end - query_part_start == 1
                and kv_tile_end - kv_tile_start == 1
                and query_part_start == kv_tile_start
            )
        if not full:
            return False
    return True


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
    separate_full_blocks: bool,
    draft_window: int = 0,
):
    total_q_blocks = round_up_to_multiple(q_len, flex_tile) // flex_tile
    total_kv_blocks = round_up_to_multiple(kv_len, flex_tile) // flex_tile
    prompt_cpu = [int(x) for x in prompt_lens.detach().cpu().tolist()]
    answer_cpu = [int(x) for x in answer_lens.detach().cpu().tolist()]

    kv_num_blocks_cpu = torch.empty((bsz, 1, total_q_blocks), dtype=torch.int32)
    kv_indices_cpu = torch.zeros((bsz, 1, total_q_blocks, total_kv_blocks), dtype=torch.int32)
    full_kv_num_blocks_cpu = (
        torch.empty((bsz, 1, total_q_blocks), dtype=torch.int32)
        if separate_full_blocks
        else None
    )
    full_kv_indices_cpu = (
        torch.zeros((bsz, 1, total_q_blocks, total_kv_blocks), dtype=torch.int32)
        if separate_full_blocks
        else None
    )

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
                draft_window=draft_window,
            )
            if separate_full_blocks:
                full_blocks = [
                    kv_block
                    for kv_block in candidates
                    if _kv_block_is_full_for_q_tile(
                        prompt_cpu[b],
                        answer_cpu[b],
                        block_size,
                        total_len,
                        q_block,
                        kv_block,
                        q_start=q_start,
                        q_len=q_len,
                        kv_start=kv_start,
                        kv_len=kv_len,
                        flex_tile=flex_tile,
                        draft_window=draft_window,
                    )
                ]
                full_block_set = set(full_blocks)
                partial_blocks = [
                    block for block in candidates if block not in full_block_set
                ]
                full_kv_num_blocks_cpu[b, 0, q_block] = len(full_blocks)
                if full_blocks:
                    full_kv_indices_cpu[
                        b, 0, q_block, : len(full_blocks)
                    ] = torch.tensor(full_blocks, dtype=torch.int32)
            else:
                partial_blocks = candidates
            kv_num_blocks_cpu[b, 0, q_block] = len(partial_blocks)
            if partial_blocks:
                kv_indices_cpu[b, 0, q_block, : len(partial_blocks)] = torch.tensor(
                    partial_blocks, dtype=torch.int32
                )

    return BlockMask.from_kv_blocks(
        kv_num_blocks_cpu.to(device=device),
        kv_indices_cpu.to(device=device),
        full_kv_num_blocks=(
            full_kv_num_blocks_cpu.to(device=device)
            if full_kv_num_blocks_cpu is not None
            else None
        ),
        full_kv_indices=(
            full_kv_indices_cpu.to(device=device)
            if full_kv_indices_cpu is not None
            else None
        ),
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
    separate_full_blocks: bool = False,
    draft_window: int = 0,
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
        prompt_lens, answer_lens, block_size, q_start=q_start, kv_start=kv_start,
        draft_window=draft_window,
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
            separate_full_blocks=separate_full_blocks,
            draft_window=draft_window,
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
    draft_window: int = 0,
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
        draft_window=draft_window,
    )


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


def diffusion_noise_seed(seed: int, noise_iteration: int, data_parallel_rank: int) -> int:
    """Derive one deterministic seed per DP microbatch.

    Ranks in the same model-parallel group share ``data_parallel_rank`` and
    therefore the same seed; different DP replicas and microbatches do not.
    """
    return (
        int(seed)
        + 1_000_003 * int(noise_iteration)
        + 10_000_019 * int(data_parallel_rank)
    ) % (2**63 - 1)


def diffusion_noise_iteration(
    offset: int,
    optimizer_step: int,
    gradient_accumulation_steps: int,
    micro_step: int,
) -> int:
    """Return the replay-stable global microbatch index used for noise."""
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if not 0 <= micro_step < gradient_accumulation_steps:
        raise ValueError("micro_step must be inside the current optimizer step")
    return (
        int(offset)
        + int(optimizer_step) * int(gradient_accumulation_steps)
        + int(micro_step)
    )


# Opt-in correctness probe (default 0 = off, nothing changes). With
# MOVA_TEACHER_PARITY_EVERY=N > 0, every N-th call of compute_block_diffusion_loss
# runs, without gradients and without touching the loss:
#   (a) the same packed [noisy | clean] forward with LoRA disabled: the clean half
#       (the frozen-base teacher) must be identical, i.e. LoRA never leaks into it;
#   (b) a plain causal forward of each row's clean content with LoRA disabled: the
#       clean half of the packed forward must match it (same model, same positions),
#       which checks the packed layout, position ids and block mask end to end;
#   (c) how much LoRA changes the noisy half (0 at init, > 0 once LoRA trains).
# Results are logged as TEACHER_PARITY lines. Costs 1 + batch_size extra forwards.
_TEACHER_PARITY_EVERY = int(os.environ.get("MOVA_TEACHER_PARITY_EVERY", "0") or 0)
_teacher_parity_calls = 0


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _maybe_teacher_parity_check(model, x, packed, hidden, forward_kwargs, cp_size: int) -> None:
    global _teacher_parity_calls
    _teacher_parity_calls += 1
    if _TEACHER_PARITY_EVERY <= 0 or (_teacher_parity_calls - 1) % _TEACHER_PARITY_EVERY:
        return
    if cp_size != 1:
        logger.info("TEACHER_PARITY skipped: context_parallel_size=%d", cp_size)
        return
    lengths = [int(v) for v in packed["valid_sequence_lengths"].tolist()]
    nolora_kwargs = dict(forward_kwargs)
    nolora_kwargs["lora_mask"] = None
    # Training-mode forwards need seq_len % chunk_size == 0; pad the plain causal
    # input at the end (it cannot affect earlier positions, and routing is per token
    # and dropless) and compare only the first ``length`` positions.
    chunk = int(getattr(model, "chunk_size", 0) or 1)
    with torch.no_grad(), disable_lora(model):
        nolora_hidden, _, _ = model(**nolora_kwargs)
        rows = []
        for b, length in enumerate(lengths):
            padded = round_up_to_multiple(length, chunk)
            ar_tokens = x.new_zeros((1, padded))
            ar_tokens[0, :length] = x[b, :length]
            ar_hidden, _, _ = model(
                tokens=ar_tokens, targets=None, token_mask=None, multi_segments=False,
                deterministic=forward_kwargs.get("deterministic", True), return_hidden_states=True,
            )
            clean = hidden[b, length:2 * length]
            clean_nolora = nolora_hidden[b, length:2 * length]
            noisy, noisy_nolora = hidden[b, :length], nolora_hidden[b, :length]
            ar = ar_hidden[0, :length]
            cos = torch.nn.functional.cosine_similarity(clean.float(), ar.float(), dim=-1)
            cos_nolora = torch.nn.functional.cosine_similarity(clean_nolora.float(), ar.float(), dim=-1)
            lora_mask = forward_kwargs.get("lora_mask")
            mask_clean = float(lora_mask[b, length:2 * length].float().sum()) if lora_mask is not None else -1.0
            mask_noisy = float(lora_mask[b, :length].float().sum()) if lora_mask is not None else -1.0
            rows.append((
                length,
                float((clean.float() - clean_nolora.float()).abs().max()),
                _rel_l2(clean, ar),
                float(cos.min()),
                _rel_l2(noisy, noisy_nolora),
                _rel_l2(clean_nolora, ar),
                float(cos_nolora.min()),
                mask_clean,
                mask_noisy,
                float(ar.float().norm(dim=-1).mean()),
            ))
    b_abs = 0.0
    b_count = 0
    for name, param in model.named_parameters():
        if ".lora_b" in name:
            b_abs += float(param.detach().float().abs().sum())
            b_count += 1
    for (length, leak, rel, min_cos, lora_effect, rel_nl, min_cos_nl,
         mask_clean, mask_noisy, ar_norm) in rows:
        logger.info(
            "TEACHER_PARITY call=%d len=%d clean_lora_leak_max|d|=%.3e clean_vs_ar_rel_l2=%.3e "
            "clean_vs_ar_min_cos=%.5f noisy_lora_effect_rel_l2=%.3e "
            "nolora_clean_vs_ar_rel_l2=%.3e nolora_clean_vs_ar_min_cos=%.5f "
            "lora_mask_sum_clean=%.0f lora_mask_sum_noisy=%.0f ar_hidden_mean_norm=%.3e "
            "local_lora_b_abs_sum=%.3e lora_b_tensors=%d",
            _teacher_parity_calls, length, leak, rel, min_cos, lora_effect, rel_nl, min_cos_nl,
            mask_clean, mask_noisy, ar_norm, b_abs, b_count,
        )


def compute_block_diffusion_loss(
    cfg,
    model,
    tokenizer,
    x,
    y,
    *,
    noise_iteration: int = 0,
    stage_timer: Optional[CUDAStageTimer] = None,
):
    """Compute the online multi-span diffusion loss on the xLLM MoVA path."""
    if stage_timer is not None:
        stage_timer.mark("start")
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
        noise_seed = diffusion_noise_seed(
            cfg.seed,
            noise_iteration,
            cfg.data_parallel_rank,
        )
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
    if stage_timer is not None:
        stage_timer.mark("packed")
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
                "Different MoVA concat_ids detected in the same model-parallel group"
            )
    total_len = packed["total_len"]
    q_start, q_len = context_parallel_local_bounds(
        total_len,
        cp_size,
        cp_rank,
        chunk_size=model_chunk_size,
    )
    mask_cpu_start = timer() if stage_timer is not None else None
    use_hybrid_attention = bool(
        getattr(cfg.blockdiff, "hybrid_flash_flex_attention", False)
    )
    if use_hybrid_attention:
        if cp_size != 1:
            raise ValueError("Hybrid Flash+Flex attention requires context_parallel_size=1")
        if getattr(cfg.model, "efficient_attn", None) != "flash":
            raise ValueError("Hybrid Flash+Flex attention requires model.efficient_attn=flash")
        if total_len % 2 != 0:
            raise ValueError(f"Hybrid attention requires an even total_len, got {total_len}")
        if torch.any(packed["prompt_lens"] != 0):
            raise ValueError("Hybrid attention requires full-sequence multi-span layout")
        row_lengths = tuple(packed["answer_lens"].detach().cpu().tolist())
        split_len, ragged_lengths = hybrid_attention_split(
            row_lengths, total_len, int(cfg.blockdiff.fixed_padded_seq_len)
        )
        noisy_block_mask = build_block_diff_mask(
            packed["prompt_lens"],
            packed["answer_lens"],
            int(cfg.blockdiff.block_size),
            total_len,
            int(x.shape[0]),
            x.device,
            sparse=bool(getattr(cfg.blockdiff, "sparse_block_mask", True)),
            q_start=0,
            q_len=split_len,
            kv_start=0,
            kv_len=total_len,
            separate_full_blocks=bool(
                getattr(cfg.blockdiff, "separate_full_blocks", False)
            ),
            draft_window=int(getattr(cfg.blockdiff, "draft_window", 0)),
        )
        block_mask = HybridFlashFlexMask(
            noisy_block_mask=noisy_block_mask,
            split_len=split_len,
            use_compiled_flex=bool(
                getattr(cfg.blockdiff, "compile_flex_attention", False)
            ),
            row_lengths=ragged_lengths,
        )
    else:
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
            draft_window=int(getattr(cfg.blockdiff, "draft_window", 0)),
        )
    if stage_timer is not None:
        stage_timer.add_cpu_ms(
            "profile_mask_host_ms_max",
            (timer() - mask_cpu_start) * 1000.0,
        )
        stage_timer.mark("mask_ready")
    position_ids = packed["position_ids"]
    active_lora_mask = packed["lora_mask"] if kl_teacher_base_model else None

    router_kl_weight = float(cfg.blockdiff.router_kl_weight)
    if router_kl_weight > 0 and cp_size != 1:
        raise ValueError("Router KL currently requires context_parallel_size=1")
    router_kl_state = (
        RouterKLContext(
            packed["kl_noisy_flat"], packed["kl_clean_flat"],
            float(cfg.blockdiff.router_kl_temperature),
        ) if router_kl_weight > 0 else None
    )
    with use_router_kl_context(router_kl_state):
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
    if stage_timer is not None:
        stage_timer.mark("model_done")
    if router_kl_weight > 0:
        if aux_loss is None:
            raise RuntimeError("Router KL enabled but no router auxiliary loss was returned")
        router_layers = int(cfg.model.num_layers) - int(cfg.model.num_dense_layers or 0)
        if router_layers <= 0:
            raise ValueError("Router KL requires at least one routed layer")
        router_kl_loss = aux_loss.float() / router_layers
    else:
        assert aux_loss is None, "Aux loss is not supported for MoVA xLLM path yet"
        router_kl_loss = None
    hidden = gather_copy_context_parallel_region(local_hidden, dim=1)
    if _TEACHER_PARITY_EVERY > 0:
        _maybe_teacher_parity_check(
            model, x, packed, hidden.detach(),
            dict(
                tokens=concat_ids, targets=None, token_mask=None, multi_segments=False,
                moe_router_load_balancing_type=cfg.moe_router_load_balancing_type,
                deterministic=cfg.deterministic, block_mask=block_mask,
                position_ids=position_ids, return_hidden_states=True,
                lora_mask=active_lora_mask,
            ),
            cp_size,
        )
    if stage_timer is not None:
        stage_timer.mark("hidden_gathered")
    output_layer = _get_output_layer(model)
    chunk_size = int(getattr(cfg.blockdiff, "selective_logits_chunk_size", 0) or 0)

    tv_noisy = packed["kl_noisy_flat"]
    tv_clean = packed["kl_clean_flat"]
    local_tv_count = int(tv_noisy.numel())
    global_tv_count = _data_parallel_max_count(local_tv_count, x.device)
    if chunk_size <= 0:
        chunk_size = _data_parallel_max_count(
            max(local_tv_count, 1),
            x.device,
        )

    def zero_loss():
        return hidden.sum() * 0.0

    tv_loss_weight = _validate_tv_only_loss_config(cfg.blockdiff)
    compute_acceptance_proxy = True
    checkpoint_tv_loss = bool(getattr(cfg.blockdiff, "checkpoint_kl_loss", True))
    use_base_teacher = kl_teacher_base_model and global_tv_count > 0

    teacher_hidden = hidden
    teacher_total_len = total_len
    teacher_clean_idx = tv_clean
    teacher_q_len = q_len

    # Optional rectifier (model.rectifier_type != none), as in the BBQ trainer:
    # the draft logits of every row except a block's last slot get
    # W2(W1[previous clean token]); the base teacher logits are never corrected.
    # Under TP the correction is this rank's vocabulary shard, like the logits.
    rectifier = getattr(model, "rectifier", None)
    if rectifier is not None and not kl_teacher_base_model:
        raise ValueError("Rectifier requires kl_teacher_base_model=true")

    def tv_from_hidden(noisy_hidden, clean_hidden, previous_ids=None, rectifier_active=None):
        if rectifier is not None:
            raw_logits, normalized_hidden = output_layer(
                noisy_hidden.unsqueeze(0), None, return_normalized_hidden=True
            )
            correction = rectifier(normalized_hidden.squeeze(0), previous_ids)
            noisy_logits = raw_logits.squeeze(0) + correction.float() * rectifier_active[:, None]
            noisy_logits = _maybe_cast_logits(cfg, noisy_logits)
        else:
            noisy_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, noisy_hidden))
        with torch.no_grad():
            if use_base_teacher:
                with disable_lora(model):
                    clean_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, clean_hidden))
            else:
                clean_logits = _maybe_cast_logits(cfg, _project_rows(output_layer, clean_hidden))
        return vocab_parallel_total_variation_detached_target(
            noisy_logits,
            clean_logits,
            fp32=cfg.blockdiff.kl_fp32,
        ).float()

    if global_tv_count > 0:
        tv_loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        tv_weight_sum = torch.zeros((), device=x.device, dtype=torch.float32)
        acceptance_proxy_metrics = _acceptance_proxy_accumulators(
            x.new_empty((0,), dtype=torch.float32),
            packed["kl_answer_pos"].new_empty((0,)),
            cfg.blockdiff.block_size,
        )
        for start in range(0, global_tv_count, chunk_size):
            project_rows = min(chunk_size, global_tv_count - start)
            local_rows = min(project_rows, max(local_tv_count - start, 0))
            end = start + local_rows
            noisy_hidden = _gather_flat_rows(hidden, tv_noisy[start:end], total_len)
            clean_hidden = _gather_flat_rows(
                teacher_hidden,
                teacher_clean_idx[start:end],
                teacher_total_len,
            )
            noisy_hidden = _pad_hidden_rows(noisy_hidden, project_rows)
            clean_hidden = _pad_hidden_rows(clean_hidden, project_rows)
            block_pos = packed["kl_answer_pos"][start:end] % cfg.blockdiff.block_size
            tv_weights = torch.ones(end - start, device=x.device, dtype=torch.float32)
            tv_args = (noisy_hidden, clean_hidden)
            if rectifier is not None:
                # The clean copy of a target's input position holds the token
                # before the predicted one (the draft's previous token at decode).
                previous_ids = torch.zeros(project_rows, dtype=torch.long, device=x.device)
                previous_ids[:local_rows] = concat_ids.flatten()[teacher_clean_idx[start:end]]
                rectifier_active = torch.zeros(project_rows, dtype=torch.bool, device=x.device)
                rectifier_active[:local_rows] = block_pos < int(cfg.blockdiff.block_size) - 1
                tv_args += (previous_ids, rectifier_active)
            tv_tokens = _maybe_checkpoint(
                tv_from_hidden,
                *tv_args,
                enabled=checkpoint_tv_loss,
            )[:local_rows]
            tv_loss_sum = tv_loss_sum + (tv_weights * tv_tokens).sum()
            chunk_proxy_metrics = _acceptance_proxy_accumulators(
                tv_tokens,
                block_pos,
                cfg.blockdiff.block_size,
            )
            for key, value in chunk_proxy_metrics.items():
                acceptance_proxy_metrics[key] = (
                    acceptance_proxy_metrics.get(key, value.new_zeros(())) + value
                )
            tv_weight_sum = tv_weight_sum + tv_weights.sum()
        uniform_tv_loss = tv_loss_sum / tv_weight_sum.clamp_min(1e-8)
        tv_loss = uniform_tv_loss
    else:
        tv_loss = zero_loss()
        uniform_tv_loss = tv_loss
        acceptance_proxy_metrics = _acceptance_proxy_accumulators(
            x.new_empty((0,), dtype=torch.float32),
            packed["kl_answer_pos"].new_empty((0,)),
            cfg.blockdiff.block_size,
        )

    if router_kl_loss is None:
        router_kl_loss = zero_loss()
    combined_loss = tv_loss_weight * tv_loss + router_kl_weight * router_kl_loss
    loss = combined_loss / cp_size
    metrics = {
        "block_size": _detach_metric(cfg.blockdiff.block_size, device=loss.device),
        "tv_loss": _detach_metric(tv_loss),
        "uniform_tv_loss": _detach_metric(uniform_tv_loss),
        "router_kl_loss": _detach_metric(router_kl_loss),
        "router_kl_weight": _detach_metric(router_kl_weight, device=loss.device),
        "hybrid_flash_flex_attention": _detach_metric(
            float(use_hybrid_attention), device=loss.device
        ),
        "compile_flex_attention": _detach_metric(
            float(getattr(cfg.blockdiff, "compile_flex_attention", False)),
            device=loss.device,
        ),
        "separate_full_blocks": _detach_metric(
            float(getattr(cfg.blockdiff, "separate_full_blocks", False)),
            device=loss.device,
        ),
        "combined_loss": _detach_metric(combined_loss),
        "lmax": _detach_metric(total_len, device=loss.device),
        "local_lmax": _detach_metric(q_len, device=loss.device),
        "teacher_lmax": _detach_metric(teacher_total_len, device=loss.device),
        "teacher_local_lmax": _detach_metric(teacher_q_len, device=loss.device),
    }
    metrics.update(acceptance_proxy_metrics)
    if stage_timer is not None:
        stage_timer.mark("loss_done")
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


def resolve_optimizer_global_batch_size(
    configured_global_batch_size: Optional[int],
    data_parallel_size: int,
    per_rank_batch_size: int,
    gradient_accumulation_steps: int,
) -> int:
    """Resolve the optimizer batch contract for this accumulation-aware trainer."""
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    actual_global_batch_size = (
        data_parallel_size * per_rank_batch_size * gradient_accumulation_steps
    )
    if configured_global_batch_size is None:
        return actual_global_batch_size
    if configured_global_batch_size != actual_global_batch_size:
        raise ValueError(
            "optimizer_global_batch_size must equal data_parallel_size * batch_size "
            "* gradient_accumulation_steps: "
            f"{configured_global_batch_size} != {data_parallel_size} * "
            f"{per_rank_batch_size} * {gradient_accumulation_steps} "
            f"({actual_global_batch_size})"
        )
    return configured_global_batch_size


def initialize_run(cfg: TrainerConf):
    """Initialize xLLM with the new trainer's accumulation-aware batch contract."""
    global_rank = get_global_rank()
    assert cfg.dump_dir != "", "Please specify dump dir."
    dump_dir = Path(cfg.dump_dir)
    mkdir([dump_dir], global_rank == 0, exist_ok=True)

    if not cfg.resume_from_checkpoint:
        ensure_no_checkpoint_artifacts(dump_dir)

    restart_infos = log_restart_infos(
        dump_dir=cfg.dump_dir,
        global_rank=global_rank,
        step=get_last_restart_step(cfg.dump_dir, global_rank),
    )
    logger.warning(f"restart infos: {restart_infos}")

    init_signal_handler()

    logger.info("Starting init of torch.distributed...")
    slurm_cfg = init_torch_distributed(cfg.nccl_timeout)
    cfg.slurm.set_values(*slurm_cfg)
    logger.info("Done init of torch.distributed.")

    logger.info("Starting init of model parallel...")
    initialize_model_parallel(
        cfg.model_parallel_size,
        cfg.context_parallel_size,
        cfg.nccl_timeout,
    )
    logger.info("Done init of model parallel.")

    logger.info(
        f"Global rank: {cfg.slurm.global_rank} -- "
        f"model   parallel rank: {cfg.model_parallel_rank}/{cfg.model_parallel_size} -- "
        f"context parallel rank: {cfg.context_parallel_rank}/{cfg.context_parallel_size} -- "
        f"data    parallel rank: {cfg.data_parallel_rank}/{cfg.data_parallel_size}"
    )

    configured_global_batch_size = cfg.optimizer_global_batch_size
    accumulation_steps = int(cfg.gradient_accumulation_steps)
    cfg.optimizer_global_batch_size = resolve_optimizer_global_batch_size(
        configured_global_batch_size,
        cfg.data_parallel_size,
        cfg.batch_size,
        accumulation_steps,
    )
    if configured_global_batch_size is None:
        logger.warning(
            "optimizer_global_batch_size was not set; inferred %d from "
            "data_parallel_size=%d, batch_size=%d, and gradient_accumulation_steps=%d",
            cfg.optimizer_global_batch_size,
            cfg.data_parallel_size,
            cfg.batch_size,
            accumulation_steps,
        )
    logger.info(
        "Optimizer global batch size: %d sequences (%d tokens); "
        "gradient accumulation steps=%d.",
        cfg.optimizer_global_batch_size,
        cfg.optimizer_global_batch_size * cfg.seq_len,
        accumulation_steps,
    )

    if cfg.slurm.is_master:
        with open(Path(cfg.dump_dir) / "config.json", "w") as handle:
            json.dump(cfg.to_dict(), handle, sort_keys=True, indent=4)
        add_logger_file_handler(os.path.join(cfg.dump_dir, "train.log"))

    if cfg.slurm.is_slurm_job:
        logger.info("Environment variable names (values omitted): %s", sorted(os.environ))
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"NCCL version: {torch.cuda.nccl.version()}")  # type: ignore


def resume_topology(cfg: MoVAXLLMTrainerConf) -> Dict[str, int]:
    """Parallel layout and batch shape a checkpoint was written with."""
    data_parallel_size = cfg.data_parallel_size
    fully_sharded_size = (
        data_parallel_size if cfg.fully_sharded_size is None else cfg.fully_sharded_size
    )
    return {
        "world_size": cfg.slurm.world_size,
        "data_parallel_size": data_parallel_size,
        "model_parallel_size": cfg.model_parallel_size,
        "context_parallel_size": cfg.context_parallel_size,
        "fully_sharded_size": fully_sharded_size,
        "replicated_size": data_parallel_size // fully_sharded_size * cfg.context_parallel_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "batch_size": cfg.batch_size,
    }


def check_resume_topology(
    saved_topology: Optional[Dict[str, int]],
    n_training_state_files: int,
    current_topology: Dict[str, int],
    data_iterator: DataIterator,
) -> bool:
    """Validate a resume across a topology change; return True if it changed.

    The model checkpoint is DCP and reshards across data parallel ranks, but
    tensor/context parallel sizes must match. The data position is only
    portable when the iterator supports a resharded resume (MoVA Arrow keeps a
    global row frontier); any other iterator would silently reuse another
    rank's position, so that case is rejected.
    """
    saved_world_size = (
        int(saved_topology["world_size"]) if saved_topology else int(n_training_state_files)
    )
    if saved_topology:
        for key in ("model_parallel_size", "context_parallel_size"):
            if int(saved_topology[key]) != int(current_topology[key]):
                raise ValueError(
                    f"Cannot resume with {key}={current_topology[key]}: the checkpoint was "
                    f"written with {key}={saved_topology[key]}"
                )
    world_size_changed = saved_world_size != int(current_topology["world_size"])
    if world_size_changed and not getattr(data_iterator, "supports_resharded_resume", False):
        raise ValueError(
            f"Checkpoint was written at world size {saved_world_size}, this run has "
            f"{current_topology['world_size']}. The {type(data_iterator).__name__} data "
            "position is per rank and cannot be redistributed; resume at the original "
            "world size (or use iter_type=arrow, whose cursor reshards)."
        )
    noise_keys = ("data_parallel_size", "gradient_accumulation_steps", "batch_size")
    noise_changed = world_size_changed or (
        saved_topology is not None
        and any(int(saved_topology[k]) != int(current_topology[k]) for k in noise_keys if k in saved_topology)
    )
    if world_size_changed:
        logger.warning(
            f"Resuming a checkpoint written at world size {saved_world_size} with world size "
            f"{current_topology['world_size']}: the data cursor is redistributed from the "
            "shared global row frontier."
        )
    if noise_changed:
        logger.warning(
            "Data parallel size, gradient accumulation or batch size changed since the "
            "checkpoint: rows land on different ranks/microbatches, so the diffusion noise "
            "and masking will not replay bit-exactly relative to an uninterrupted run."
        )
    return world_size_changed


def get_optim_state(
    model,
    optimizer,
    dcp,
    scheduler,
    state: State,
    data_iterator: DataIterator,
    timings: Timings,
    topology: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    optim_state_dict = get_sharded_optimizer_state(model, optimizer, dcp)
    training_state_dict = {
        "scheduler": scheduler.state_dict(),
        "step": state.step,
        "scale": state.scale,
        "scale_updates": state.scale_updates,
        "clip_cumulative": state.clip_cumulative,
        "n_real_tokens": state.n_real_tokens,
        "file_position": data_iterator.get_position(),
        "timings": timings.to_dict(),
    }
    if topology is not None:
        training_state_dict["topology"] = dict(topology)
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
    data_iterator.set_position(reloaded_training_state_dict["file_position"])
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


def _debug_tp_replica_check(model, step: int) -> None:
    """Opt-in debug check (MOVA_DEBUG_TP_REPLICA_CHECK=1): log whether the
    shared routed-expert LoRA parameters are bit-identical across TP ranks.
    Collective over all ranks; the verdict covers every rank."""
    result = check_tp_replicated_lora_params(model)
    totals = torch.tensor(
        [result["params"], result["elements"], result["mismatched"]],
        dtype=torch.int64,
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    params, elements, mismatched = (int(v) for v in totals.tolist())
    logger.info(
        "TP_REPLICA_CHECK step=%d tagged_params_all_ranks=%d "
        "local_elements_all_ranks=%d mismatched=%d result=%s",
        step, params, elements, mismatched,
        "PASS" if params > 0 and mismatched == 0 else "FAIL",
    )


def _run_training(cfg: TrainerConf, resources: "RunResources"):
    gc.disable()
    t_start = timer()

    # initialize distributed mode / signal handler / model parallel
    initialize_run(cfg)
    resources.start_logging(cfg)

    # random seed & enable tf32
    manual_seed(cfg)
    torch.backends.cuda.matmul.allow_tf32 = True

    if cfg.model.arch != "transformer":
        raise ValueError("MoVA multi-span training requires model.arch=transformer")
    if REQUIRE_MOVA_VALUES and cfg.model.num_values <= 0:
        raise ValueError("MoVA multi-span training requires model.num_values > 0")
    if MODEL_CONFIG_CHECK is not None:
        MODEL_CONFIG_CHECK(cfg)
    if cfg.context_parallel_size != 1:
        raise ValueError("MoVA BlockMask currently requires context_parallel_size=1")
    if cfg.model.fused_block:
        raise ValueError("MoVA multi-span training requires model.fused_block=false")
    if cfg.model.lora_rank <= 0:
        raise ValueError("MoVA multi-span training requires model.lora_rank > 0")
    if cfg.optimizer_global_batch_size is None:
        raise ValueError("Set optimizer_global_batch_size explicitly for reproducible accumulation")

    # tokenizer / data iterator
    tokenizer = build_tokenizer(cfg.tokenizer)
    data_iterator: DataIterator = build_mova_training_iterator(tokenizer, cfg)
    resources.data_iterator = data_iterator

    # only process 0 prints
    if cfg.slurm.global_rank > 0 and cfg.disable_workers_print:
        logger.info(f"No print for worker {cfg.slurm.global_rank}")
        logger.disabled = True

    # model / optimizer paths
    model_path, optim_path, training_state_path = get_latest_checkpoint_paths_for_sharded_states(
        cfg.dump_dir, cfg.slurm.global_rank, cfg.fully_sharded_size, cfg.dcp_for_optimizer,
        world_size=cfg.slurm.world_size,
    )
    assert (model_path is None) == (optim_path is None)
    if model_path is not None and cfg.data_position_checkpoint_dir:
        raise ValueError(
            "data_position_checkpoint_dir cannot be combined with a normal dump_dir resume"
        )
    if model_path is None:
        restore_data_position_only(cfg, data_iterator)

    logger.info("Start building of model...")
    cfg.model.vocab_size = tokenizer.vocab_size
    if MODEL_VOCAB_SIZE is not None:
        if int(MODEL_VOCAB_SIZE) < tokenizer.vocab_size:
            raise ValueError(
                f"MODEL_VOCAB_SIZE={MODEL_VOCAB_SIZE} is smaller than the tokenizer "
                f"vocabulary ({tokenizer.vocab_size})"
            )
        cfg.model.vocab_size = int(MODEL_VOCAB_SIZE)
        logger.info(
            "Model vocab_size=%d from the checkpoint (tokenizer has %d tokens).",
            cfg.model.vocab_size, tokenizer.vocab_size,
        )
        # initialize_run dumped config.json with vocab_size=-1, which a reload
        # (xllm.reloading) would replace by the tokenizer size and then fail to load
        # the padded embedding / LM head. Record the size the model is built with.
        if cfg.slurm.is_master:
            with open(Path(cfg.dump_dir) / "config.json", "w") as handle:
                json.dump(cfg.to_dict(), handle, sort_keys=True, indent=4)
    model = build_model(
        cfg.model, dtype=cfg.dtype,
        fully_sharded_size=cfg.fully_sharded_size,
        fp32_reduce_scatter=cfg.fp32_reduce_scatter,
        reshard_after_forward=cfg.reshard_after_forward,
        forward_prefetch=cfg.forward_prefetch, tokenizer=tokenizer
    )
    if cfg.blockdiff.enabled and cfg.blockdiff.freeze_router_bias:
        if not cfg.model.lora_freeze_base:
            raise ValueError('Frozen teacher routing requires model.lora_freeze_base=true')
        frozen_router_count = freeze_teacher_router_bias(model)
        logger.info('Frozen teacher: disabled bias updates for %d routers.', frozen_router_count)
    log_lora_layout(model)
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
    mloggers: Dict[str, MetricLogger] = {
        k: build_mlogger(cfg.dump_dir, k, enable_loggers, enable_wandb) for k in to_log
    }
    resources.mloggers = mloggers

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
    resources.checkpointer = checkpointer

    # reload model if available
    if model_path is not None:
        logger.info(f"Reloading model checkpoint from {model_path} ...")
        hsdp_group = get_hybrid_shard_data_parallel_group()
        # reload sharded model state
        reloaded_model_state_dict = get_model_state(model, full_state=False)
        # dist_ckpt.load rejects target keys the checkpoint lacks, while
        # set_model_state -> FSDP load_state_dict rejects model keys the dict lacks.
        # With a LoRA-only checkpoint (save_base_weights=false) both fire, so load
        # through the intersected dict and then merge: the LoRA keys take the
        # checkpoint's values and the base keys keep whatever the model holds.
        load_state_dict = _restrict_state_dict_to_checkpoint(
            reloaded_model_state_dict, model_path
        )
        if load_state_dict is not reloaded_model_state_dict:
            # A partial (LoRA-only) checkpoint. The model was just built, so the base
            # keys hold constructor init, not MOVA_BASE_MODEL_DIR: the base-model
            # branch below is an elif and never runs on resume. Resuming that way
            # trains LoRA on a random base and the KL teacher (the same model under
            # disable_lora) is random too, which is the "collapse" to loss 0.074 in
            # mova_build/README.md section 12. Load the base first, then re-read the
            # state so the merge carries the real base values.
            if cfg.base_model_dir is None:
                raise ValueError(
                    f"Checkpoint {model_path} holds only part of the model and "
                    "base_model_dir is not set; refusing to resume on a randomly "
                    "initialised base."
                )
            del load_state_dict, reloaded_model_state_dict
            _load_base_model_weights(model, cfg)
            reloaded_model_state_dict = get_model_state(model, full_state=False)
            load_state_dict = _restrict_state_dict_to_checkpoint(
                reloaded_model_state_dict, model_path
            )
        dist_ckpt.load(load_state_dict, checkpoint_id=model_path, process_group=hsdp_group)
        reloaded_model_state_dict.update(load_state_dict)
        del load_state_dict
        set_model_state(model, reloaded_model_state_dict, full_state=False)
        del reloaded_model_state_dict
        logger.info("Reloaded model.")

        # Read the training state before the optimizer so a topology change is
        # rejected or accepted before any optimizer shard is interpreted.
        assert training_state_path is not None
        logger.info(f"Reloading training state checkpoint from {training_state_path} ...")
        reloaded_training_state_dict = torch.load(training_state_path, map_location="cpu", weights_only=False)
        check_resume_topology(
            reloaded_training_state_dict.get("topology"),
            count_training_state_files(Path(training_state_path).parent.parent),
            resume_topology(cfg),
            data_iterator,
        )

        # reload optimizer if available
        assert optim_path is not None
        logger.info(f"Reloading optimizer checkpoint from {optim_path} ...")
        # Load in the format the checkpoint was WRITTEN in, not the one this run
        # will write: a DCP save leaves optimizer.tpXX/.metadata, a torch.save one
        # leaves optimizer.tpXX/optim<master_rank>.pt. That lets a run switch to
        # dcp_for_optimizer=true by resuming an existing torch.save checkpoint.
        # The switch matters: the torch.save path writes each rank's local slice of
        # FSDP's flat params, and with LoRA ~97% of the trainable elements sit in
        # shard 0, so ranks 0/1 wrote several GB alone and stalled the other ranks
        # into an NCCL timeout. The DCP path re-chunks every parameter's state evenly across
        # the FSDP group (torch fsdp/_optim_utils.py, shard_state), ~1/16 per rank.
        optim_dir = Path(optim_path) if cfg.dcp_for_optimizer else Path(optim_path).parent
        saved_as_dcp = (optim_dir / ".metadata").exists()
        if saved_as_dcp != cfg.dcp_for_optimizer:
            logger.info(
                f"Optimizer checkpoint was saved with dcp_for_optimizer={saved_as_dcp}; "
                f"loading it that way (this run saves with dcp_for_optimizer={cfg.dcp_for_optimizer})."
            )
        if saved_as_dcp:
            reloaded_optim_state_dict = get_sharded_optimizer_state(model, optimizer, True)
            dist_ckpt.load(reloaded_optim_state_dict, checkpoint_id=optim_dir, process_group=hsdp_group)
            set_sharded_optimizer_state(model, optimizer, reloaded_optim_state_dict, True)
            del reloaded_optim_state_dict
        else:
            optim_path = optim_dir / sharded_optim_name(
                get_master_rank_in_replicated_group(cfg.slurm.global_rank, cfg.fully_sharded_size)
            )
            topology = resume_topology(cfg)
            layout_mismatch = torch_save_optimizer_layout_mismatch(
                optim_dir,
                fully_sharded_size=topology["fully_sharded_size"],
                replicated_size=topology["replicated_size"],
                model_parallel_size=topology["model_parallel_size"],
                model_parallel_rank=cfg.model_parallel_rank,
            )
            if layout_mismatch is not None:
                if cfg.reset_optimizer_on_mismatch:
                    logger.warning(
                        f"{layout_mismatch}. reset_optimizer_on_mismatch=True, "
                        "using fresh optimizer state."
                    )
                else:
                    raise ValueError(
                        f"{layout_mismatch}. Per-rank torch.save optimizer shards are "
                        "named by replicated-group master rank and cannot be resharded, so "
                        "loading them at this topology would restore the wrong slices. "
                        "Resume once at the original topology with dcp_for_optimizer=true "
                        "(the next checkpoint is then resharded by DCP), or set "
                        "reset_optimizer_on_mismatch=true to start from a fresh optimizer."
                    )
            else:
                reloaded_optim_state_dict = torch.load(optim_path, map_location="cpu", weights_only=False)
                check_local_optimizer_state_layout(optimizer, reloaded_optim_state_dict)
                optimizer.load_state_dict(reloaded_optim_state_dict)
                del reloaded_optim_state_dict
        logger.info("Reloaded optimizer.")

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
        base_optim_path = _load_base_model_weights(model, cfg)
        hsdp_group = get_hybrid_shard_data_parallel_group()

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

    precompile_flex_attention(model, cfg, state.step)

    # build batch iterator
    logger.info("Building batch iterator ...")
    # MOVA_DATA_PREFETCH=1: read the next batch on a background thread (and pin
    # it) while this one trains; checkpoint positions still name the last batch
    # handed out (xllm/data/iterator/prefetch.py). Default off.
    data_prefetch = os.environ.get("MOVA_DATA_PREFETCH", "0") == "1"
    if data_prefetch:
        data_iterator = PrefetchIterator(data_iterator, pin_memory=True)
        resources.data_iterator = data_iterator
        logger.info("Background batch prefetch enabled (pinned, non-blocking H2D).")
    batch_iterator = iter(data_iterator)

    logger.info("Checking torch randomness...")
    check_random_for_sync(1024)
    logger.info(f"Pass torch randomness checking.")

    logger.info(
        f"Re-initializing CUDA seed to {cfg.seed} + {cfg.slurm.global_rank}"
    )
    seed = cfg.seed + cfg.slurm.global_rank
    torch.cuda.manual_seed(seed)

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
    calibration_start_step = state.step
    calibration_durations = []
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
    # Operational stops must not change the scientific horizon used by staged
    # block sizes, optimizer resets, and LR schedules. Save before returning.
    run_until_step = cfg.steps if cfg.run_until_step is None else cfg.run_until_step
    tp_replica_check = os.environ.get("MOVA_DEBUG_TP_REPLICA_CHECK", "0") == "1"
    tp_replica_check_every = (
        int(os.environ.get("MOVA_DEBUG_TP_REPLICA_CHECK_EVERY", "0"))
        if tp_replica_check else 0
    )
    step_profiler = StepProfiler(cfg.slurm.global_rank, cfg.dump_dir, logger)
    while state.step < run_until_step:
        if micro_step == 0:
            step_profiler.at_step_boundary(state.step)
            optimizer_step_started = timer()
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
        if data_prefetch:
            pinned = data_iterator.last_pinned or {}
            x = prefetch_to_device(batch.x, pinned.get("x"))
            y = prefetch_to_device(batch.y, pinned.get("y"))
            mask = prefetch_to_device(batch.mask, pinned.get("mask"))
        else:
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

        cfg.blockdiff.block_size = select_training_block_size(
            cfg.blockdiff,
            state.step,
            total_steps=cfg.steps,
        )
        noise_iteration = diffusion_noise_iteration(
            cfg.blockdiff.noise_iteration_offset,
            state.step,
            grad_accum_steps,
            micro_step,
        )
        supervision_y = prepare_supervision_labels(x, y, mask, input_aligned=cfg.iter_type == "arrow")
        profile_every_steps = int(cfg.blockdiff.profile_cuda_every_steps)
        profile_this_microbatch = (
            profile_every_steps > 0
            and state.step % profile_every_steps == 0
            and micro_step == 0
        )
        stage_timer = CUDAStageTimer() if profile_this_microbatch else None
        raw_loss, bbq_metrics = compute_block_diffusion_loss(
            cfg,
            model,
            tokenizer,
            x,
            supervision_y,
            noise_iteration=noise_iteration,
            stage_timer=stage_timer,
        )
        if cfg.iter_type == "arrow":
            bbq_metrics["input_tokens_per_microbatch"] = int(np.count_nonzero(batch.x >= 0))
            bbq_metrics["target_tokens_per_microbatch"] = int(np.count_nonzero(batch.y != IGNORE_INDEX))
            bbq_metrics["arrow_consumed_tokens_per_rank"] = data_iterator.consumed_tokens
        loss = state.scale * raw_loss
        train_loss = loss

        curr_loss = loss.item() / state.scale
        losses.append(curr_loss)
        train_loss = train_loss / grad_accum_steps
        if stage_timer is not None:
            stage_timer.mark("backward_start")
        train_loss.backward()
        if stage_timer is not None:
            stage_timer.mark("backward_done")
            bbq_metrics.update(stage_timer.finish())
        for key, value in bbq_metrics.items():
            bbq_metric_buffers.setdefault(key, []).append(value)
        micro_step += 1

        # calc stats
        s_stats = timer()
        timings.forward_backward += s_stats - s_fwd_bwd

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

        # Shared routed-expert LoRA: each TP rank only saw the slots of its
        # own experts, so sum those gradients over TP before clipping.
        # The replicated rectifier W1/gate likewise only saw this rank's vocabulary rows of W2.
        if cfg.model.lora_expert_mode == "shared" or cfg.model.rectifier_type != "none":
            sum_tp_replicated_lora_grads(model)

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
        if tp_replica_check_every > 0 and state.step % tp_replica_check_every == 0:
            _debug_tp_replica_check(model, state.step)

        # Calibrate on actual production throughput, not a linear node-count
        # extrapolation. Discard startup/compile steps and agree across ranks.
        if cfg.checkpoint_interval_seconds > 0:
            calibration_age = state.step - calibration_start_step
            if 5 < calibration_age <= cfg.checkpoint_calibration_steps:
                calibration_durations.append(timer() - optimizer_step_started)
            if calibration_age == cfg.checkpoint_calibration_steps:
                steady_step_seconds = reduce_scalar(
                    statistics.median(calibration_durations), op="max"
                )
                cfg.dump_freq = max(1, round(cfg.checkpoint_interval_seconds / steady_step_seconds))
                logger.info(
                    "Checkpoint calibration: %.3fs/step -> save every %d steps (target %.0fs).",
                    steady_step_seconds, cfg.dump_freq, cfg.checkpoint_interval_seconds,
                )
                if cfg.slurm.is_master:
                    (Path(cfg.dump_dir) / "checkpoint-interval.json").write_text(json.dumps({
                        "calibrated_at_step": state.step,
                        "steady_step_seconds": steady_step_seconds,
                        "checkpoint_steps": cfg.dump_freq,
                        "target_seconds": cfg.checkpoint_interval_seconds,
                    }, indent=2) + "\n")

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

        if state.step % cfg.gc_collect_freq == 0:
            gc.collect()

        # Release the caching allocator's slack. The TV-loss chunk loop sizes
        # itself from a DP-group max, so each new maximum maps another ~3 GiB
        # segment that is never returned until a checkpoint. The cost is a small
        # fraction of a step.
        if cfg.blockdiff.empty_cache_freq > 0 and state.step % cfg.blockdiff.empty_cache_freq == 0:
            gc.collect()
            torch.cuda.empty_cache()

        if state.step % cfg.log_freq == 0:
            delta = timer() - t0

            gpu_info = gpu_monitor.get_stats()
            agg_gpu_info = gpu_monitor.aggregate_gpu_info(gpu_info)
            avg_loss, max_loss = np.mean(losses).item(), max(losses)
            avg_gnorm, max_gnorm = np.mean(grad_norms).item(), max(grad_norms)
            wps = window_real_tokens / cfg.slurm.world_size / delta
            positions_per_s = last_npos * cfg.data_parallel_size / cfg.slurm.world_size / delta

            # agg across gpus
            global_avg_loss = reduce_scalar(avg_loss, op='mean')
            global_max_loss = reduce_scalar(max_loss, op='max')

            scale_info = f"scale: {state.scale}, " if cfg.loss_rescaling else ""
            logging_info = (
                f"step: {state.step:7d} ({100 * state.step / cfg.steps:.1f}%), "
                f"lr: {curr_lr:.2e}, "
                f"batch size: {global_batch_size} ({cfg.batch_size}x{grad_accum_steps}), "
                f"tokens: {n_tokens:.1f}B, "
                f"loss: {avg_loss:.3f} ({max_loss:.3f}), "
                f"gnorm: {avg_gnorm:.3f} ({max_gnorm:.3f}), "
                f"gpu usage: {gpu_info['gpu_usage']:5.1f}%, "
                f"gpu mem: {agg_gpu_info['gpus/used_memory_gb_MAX']:.1f}GB, "
                f"{scale_info}"
                f"t: {delta:.2f}s, "
                f"wps: {wps:.0f}, "
                f"pos/s: {positions_per_s:.0f}, "
                f" || "
                f"llm loss: {global_avg_loss:.3f} ({global_max_loss:.3f}), "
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
                "gpu_mem_gb": agg_gpu_info["gpus/used_memory_gb_MAX"],
                "alloc_retries": agg_gpu_info["gpus/num_alloc_retries_MAX"],
            }
            if cfg.iter_multi.packing_type == "best_fit":
                metrics.update({
                    "padding ratio": padding_ratio,
                    "truncation ratio": truncation_ratio,
                })
            if bbq_metric_buffers:
                bbq_metrics = {}
                for key, values in bbq_metric_buffers.items():
                    reduction = 'max' if key.startswith("profile_") else 'mean'
                    bbq_metrics[key] = reduce_scalar(
                        _mean_metric(values), op=reduction
                    )
                _finalize_acceptance_proxy_metrics(
                    bbq_metrics,
                    cfg.blockdiff.block_size,
                    cfg.blockdiff.previous_block_size,
                )
                metrics.update(bbq_metrics)
                logging_info += (
                    f", mova tv: {bbq_metrics.get('tv_loss', 0.0):.4f}, "
                    f"lmax: {bbq_metrics.get('lmax', 0.0):.0f}"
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

        if cfg.disable_checkpointing:
            should_checkpoint = False
        elif cfg.run_until_step is not None and state.step == run_until_step:
            should_checkpoint = True
        elif explicit_checkpoint_steps:
            should_checkpoint = state.step in explicit_checkpoint_steps
        else:
            should_checkpoint = cfg.dump_freq > 0 and (
                state.step % cfg.dump_freq == 0 or state.step == cfg.steps
            )
        should_eval = cfg.eval_freq > 0 and (state.step % cfg.eval_freq == 0 or state.step == cfg.steps)

        if should_checkpoint:
            # Must pair with gc.collect() like :2287 and :2493. gc.disable() at :2020
            # is never re-enabled, so without this the cyclic garbage from the whole
            # step -- compiled FlexAttention graphs, use_reentrant=False checkpoint
            # graphs, per-microbatch state dicts -- is still reachable when
            # get_model_state unshards every FSDP module and offloads it to host RAM.
            # The symptom is host OOM (OUT_OF_ME+) or a silent hang after a
            # dump that had already reported success.
            gc.collect()
            torch.cuda.empty_cache()
            s_ckpt_state = timer()
            sharded_model_state = None
            if not cfg.save_base_weights and os.environ.get("MOVA_CKPT_LORA_DIRECT", "0") == "1":
                # Unshard only the FSDP units that own LoRA tensors instead of
                # the whole model (see xllm/lora_state_dict.py). Same keys,
                # chunking and values as the filtered generic path below.
                sharded_model_state = get_lora_sharded_model_state(model)
                if sharded_model_state is not None:
                    logger.info(
                        "Saving LoRA-only checkpoint (direct): %d tensors.", len(sharded_model_state)
                    )
            if sharded_model_state is None:
                sharded_model_state = get_model_state(model, full_state=False)
                if not cfg.save_base_weights:
                    sharded_model_state = _lora_only_state_for_save(sharded_model_state)
            logger.info(
                "CKPT_PHASES gc+empty_cache=%.1fs model_state=%.1fs",
                s_ckpt_state - s_checkpointing,
                timer() - s_ckpt_state,
            )
            optim_state, training_state = get_optim_state(
                model, optimizer, cfg.dcp_for_optimizer, scheduler, state, data_iterator, timings,
                topology=resume_topology(cfg),
            )

            checkpointer.save_latest_checkpoint(
                model_state=sharded_model_state,
                optimizer_state=optim_state if cfg.save_optimizer_state else None,
                training_state=training_state,
                step=state.step,
            )
            # Rank-stamped so a post-dump stall can be attributed. Rank 0 is the
            # only rank whose log we normally get (see disable_workers_print), so
            # without this there is no way to tell "rank 0 was late" from "some
            # rank never returned".
            logger.warning(
                "CKPT_DONE rank=%d step=%d took=%.1fs",
                cfg.slurm.global_rank,
                state.step,
                timer() - s_checkpointing,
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
    if tp_replica_check:
        _debug_tp_replica_check(model, state.step)
    logger.info(
        "Reached %d steps (configured training steps: %d).",
        state.step,
        cfg.steps,
    )


def main(cfg: TrainerConf):
    """Run the MoVA objective with the current xLLM cleanup lifecycle."""
    resources = RunResources()
    try:
        _run_training(cfg, resources)
    except BaseException:
        # Print the failure before cleanup: close() destroys the process group, which blocks while the
        # other ranks wait in a collective, so a single-rank error (e.g. a CUDA OOM) would otherwise never
        # surface. Workers' loggers are usually disabled, so write to stderr directly.
        import traceback
        rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "?"))
        sys.stderr.write(f"[rank {rank}] training failed, cleaning up:\n")
        traceback.print_exc()
        sys.stderr.flush()
        cleanup_result = resources.close(exit_code=1)
        cleanup_error = cleanup_result.as_error()
        if cleanup_error is not None:
            logger.exception("MoVA cleanup also failed: %s", cleanup_error)
        raise
    else:
        cleanup_result = resources.close(exit_code=0)
        cleanup_error = cleanup_result.as_error()
        if cleanup_error is not None:
            if cleanup_result.errors:
                raise cleanup_error from cleanup_result.errors[0][1]
            raise cleanup_error


def cli_main() -> None:
    """Command-line entry point: build the config from the CLI and train."""
    initialize_logger()
    _rewrite_legacy_cli_args()
    logger.info("Done setting logger.")
    setup_env()
    log_host()
    logger.info("Done setting env.")

    cfg = MoVAXLLMTrainerConf(
        tokenizer=TokenizerConf(),
        slurm=SlurmConf(),
        model=ModelConf(),
        optim=OptimConf(),
        valid=ValidConf(),
        diffusion=DiffusionConf(),
        blockdiff=MoVAXLLMBlockDiffConf(),
        iter_type="multi",
        iter_jsonl=SingleJSONLIteratorConfig(),
        iter_multi=MultiJSONLIteratorConfig(),
        iter_arrow=ArrowIteratorConfig(),
        iter_rollout_jsonl=RolloutJSONLIteratorConfig(),
        iter_multi_rollout_jsonl=MultiRolloutJSONLIteratorConfig(),
    )
    cfg = cfg_from_cli(cfg)
    if cfg.iter_type == "arrow":
        # The training loop passes input_aligned=True to prepare_supervision_labels.
        logger.info("Reading input-aligned Arrow labels without replay shifting.")
    hybrid_attention = os.environ.get("MOVA_HYBRID_FLASH_FLEX_ATTENTION")
    if hybrid_attention is not None:
        normalized = hybrid_attention.strip().lower()
        if normalized not in {"true", "false"}:
            raise ValueError(
                "MOVA_HYBRID_FLASH_FLEX_ATTENTION must be true or false when set"
            )
        cfg.blockdiff.hybrid_flash_flex_attention = normalized == "true"
    if cfg.blockdiff.hybrid_flash_flex_attention:
        logger.info(
            "Hybrid attention enabled: noisy queries use FlexAttention and "
            "clean queries use causal FlashAttention."
        )
    compile_flex_attention = os.environ.get(
        "MOVA_COMPILE_FLEX_ATTENTION", "0"
    ).lower() in ("1", "true", "yes")
    if compile_flex_attention:
        cfg.blockdiff.compile_flex_attention = True
        logger.info("Compiled FlexAttention wrapper enabled.")
    selective_ckpt_interval = os.environ.get(
        "MOVA_LAYERWISE_CKPT_SKIP_INTERVAL"
    )
    if selective_ckpt_interval is not None:
        selective_ckpt_interval = int(selective_ckpt_interval)
        if selective_ckpt_interval <= 0:
            raise ValueError(
                "MOVA_LAYERWISE_CKPT_SKIP_INTERVAL must be positive when set"
            )
        if not cfg.model.layerwise_ckpt:
            raise ValueError(
                "Selective checkpoint skipping requires model.layerwise_ckpt=true"
            )
        cfg.model.layerwise_ckpt_skip_interval = selective_ckpt_interval
        logger.info(
            "Selective activation checkpointing enabled: every %dth layer "
            "retains activations instead of recomputing them.",
            selective_ckpt_interval,
        )
    sparse_lora_mask_compute = os.environ.get(
        "MOVA_LORA_SPARSE_MASK_COMPUTE", "0"
    ).lower() in ("1", "true", "yes")
    if sparse_lora_mask_compute:
        if cfg.model.lora_dropout != 0.0:
            raise ValueError(
                "Sparse masked LoRA compute requires model.lora_dropout=0"
            )
        cfg.model.lora_sparse_mask_compute = True
        logger.info(
            "Sparse masked LoRA enabled: adapter GEMMs run only on active tokens."
        )
    # The multi-span objective always uses the frozen base model as the clean
    # teacher and applies LoRA only to supervised tokens on the noisy branch.
    # Keep this invariant even if a caller passes the opposite CLI value.
    cfg.blockdiff.kl_teacher_base_model = True
    logger.info(
        "Using full-sequence multi-span layout: [noisy sequence | clean sequence] "
        "with kl_teacher_base_model=true"
    )
    main(cfg)
