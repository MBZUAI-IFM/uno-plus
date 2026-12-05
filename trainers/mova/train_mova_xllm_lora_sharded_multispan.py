"""Full-sequence multi-span MoVA trainer on the native xLLM sharded-LoRA path.

This entrypoint keeps the optimizer, distributed model, attention mask, and
loss implementation from ``trainers/mova/train_mova_xllm_lora_sharded.py``.  It replaces only
the compact-batch construction with a full-sequence layout:

    [noisy full sequence | clean full sequence]

``labels != -100`` is the single source of truth for assistant target tokens.
Only those tokens are corrupted, paired for KL/TV, selected for shifted CE,
and routed through LoRA on the noisy branch.  Non-target system/user/tool
tokens remain clean in both copies.  Disjoint target spans are supported.

The existing block-diffusion attention rule is reused with ``prompt_len=0``
and ``answer_len=valid_input_len``.  Each row is duplicated before batch-level
padding, so a short row stays short while a full configured 16K row produces
an internal forward sequence of up to 32K tokens.
"""

import os
from typing import Optional

import torch

try:
    from . import train_mova_xllm_lora_sharded as base
except ImportError:  # pragma: no cover - keeps direct script execution working.
    import train_mova_xllm_lora_sharded as base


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
        if torch.any(y == base.IGNORE_INDEX):
            return y
        raise ValueError(
            "MoVA multi-span replay requires token_mask, or pre-aligned labels containing -100"
        )
    if token_mask.shape != x.shape:
        raise ValueError(f"token_mask shape {token_mask.shape} != token shape {x.shape}")

    active = token_mask[:, :-1].to(dtype=torch.bool) & (x[:, 1:] >= 0)
    if torch.any(y[:, :-1][active] != x[:, 1:][active]):
        raise ValueError("Replay violates y[:, :-1] == x[:, 1:] on supervised tokens")
    labels = torch.full_like(y, base.IGNORE_INDEX)
    labels[:, 1:] = torch.where(
        active,
        x[:, 1:],
        torch.full_like(x[:, 1:], base.IGNORE_INDEX),
    )
    return labels


def _count_target_spans(target_mask: torch.Tensor) -> torch.Tensor:
    """Count contiguous True runs independently for every batch row."""
    if target_mask.ndim != 2:
        raise ValueError(f"target_mask must have shape [B, L], got {target_mask.shape}")
    previous = torch.zeros_like(target_mask)
    previous[:, 1:] = target_mask[:, :-1]
    return (target_mask & ~previous).sum(dim=1)


def arrow_input_aligned_labels(x, y, token_mask):
    """Arrow labels already refer to the same input token; never shift again."""
    active = y != base.IGNORE_INDEX
    if x.shape != y.shape or torch.any(x[active] != y[active]):
        raise ValueError("Arrow labels must match input IDs at supervised positions")
    return y


SEQ_BUCKET = base.SEQ_BUCKET
"""Forward-length quantum for the compact layout.

Setting ``blockdiff.fixed_padded_seq_len=0`` lets ``total_len`` follow the batch's
longest row instead of a fixed 32,768, which is what removes the padding cost
(faster steps and lower peak memory). Per-row lengths would otherwise give
torch.compile a new FlexAttention graph every micro-batch, so lengths are
rounded up to this bucket: 16384/2048 keeps the shape count at <= 8 while
staying a multiple of the 128 FlexAttention tile the sparse block mask needs.
"""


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
    shape_len = base.round_up_to_multiple(min(int(max_row_len), int(sequence_len)), SEQ_BUCKET)
    return base.round_up_to_multiple(2 * shape_len, int(pad_multiple))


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
    pad_multiple = base.FLEX_TILE if pad_multiple is None else int(pad_multiple)
    if pad_multiple <= 0:
        raise ValueError(f"pad_multiple must be positive, got {pad_multiple}")

    target_mask = y != base.IGNORE_INDEX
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
        noisy_targets, _ = base.q_xt_full(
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


# compute_block_diffusion_loss resolves this symbol from the base module at
# runtime.  Replacing it preserves the rest of the proven sharded trainer.
base.build_compact_batch = build_full_sequence_multispan_batch
base.compact_total_len = multispan_total_len
base.prepare_supervision_labels = replay_next_token_to_multispan_labels


def main() -> None:
    base.initialize_logger()
    base._rewrite_legacy_cli_args()
    base.logger.info("Done setting logger.")
    base.setup_env()
    base.log_host()
    base.logger.info("Done setting env.")

    cfg = base.MoVAXLLMTrainerConf(
        tokenizer=base.TokenizerConf(),
        slurm=base.SlurmConf(),
        model=base.ModelConf(),
        optim=base.OptimConf(),
        valid=base.ValidConf(),
        diffusion=base.DiffusionConf(),
        blockdiff=base.MoVAXLLMBlockDiffConf(),
        iter_type="multi",
        iter_jsonl=base.SingleJSONLIteratorConfig(),
        iter_multi=base.MultiJSONLIteratorConfig(),
        iter_arrow=base.ArrowIteratorConfig(),
        iter_rollout_jsonl=base.RolloutJSONLIteratorConfig(),
        iter_multi_rollout_jsonl=base.MultiRolloutJSONLIteratorConfig(),
    )
    cfg = base.cfg_from_cli(cfg)
    if cfg.iter_type == "arrow":
        base.prepare_supervision_labels = arrow_input_aligned_labels
        base.logger.info("Reading input-aligned Arrow labels without replay shifting.")
    hybrid_attention = os.environ.get("MOVA_HYBRID_FLASH_FLEX_ATTENTION")
    if hybrid_attention is not None:
        normalized = hybrid_attention.strip().lower()
        if normalized not in {"true", "false"}:
            raise ValueError(
                "MOVA_HYBRID_FLASH_FLEX_ATTENTION must be true or false when set"
            )
        cfg.blockdiff.hybrid_flash_flex_attention = normalized == "true"
    if cfg.blockdiff.hybrid_flash_flex_attention:
        base.logger.info(
            "Hybrid attention enabled: noisy queries use FlexAttention and "
            "clean queries use causal FlashAttention."
        )
    compile_flex_attention = os.environ.get(
        "MOVA_COMPILE_FLEX_ATTENTION", "0"
    ).lower() in ("1", "true", "yes")
    if compile_flex_attention:
        cfg.blockdiff.compile_flex_attention = True
        base.logger.info("Compiled FlexAttention wrapper enabled.")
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
        base.logger.info(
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
        base.logger.info(
            "Sparse masked LoRA enabled: adapter GEMMs run only on active tokens."
        )
    # The multi-span objective always uses the frozen base model as the clean
    # teacher and applies LoRA only to supervised tokens on the noisy branch.
    # Keep this invariant even if a caller passes the opposite CLI value.
    cfg.blockdiff.kl_teacher_base_model = True
    base.logger.info(
        "Using full-sequence multi-span layout: [noisy sequence | clean sequence] "
        "with kl_teacher_base_model=true"
    )
    base.main(cfg)


if __name__ == "__main__":
    main()
