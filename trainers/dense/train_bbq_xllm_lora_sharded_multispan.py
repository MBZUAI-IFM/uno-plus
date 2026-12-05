"""Full-sequence multi-span BBQ trainer on the native xLLM sharded-LoRA path.

This entrypoint keeps the optimizer, distributed model, attention mask, and
loss implementation from ``trainers/dense/train_bbq_xllm_lora_sharded.py``.  It replaces only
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

from typing import Optional

import torch

try:
    from . import train_bbq_xllm_lora_sharded as base
except ImportError:  # pragma: no cover - keeps direct script execution working.
    import train_bbq_xllm_lora_sharded as base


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
    pad_multiple = base.FLEX_TILE if pad_multiple is None else int(pad_multiple)
    if pad_multiple <= 0:
        raise ValueError(f"pad_multiple must be positive, got {pad_multiple}")

    target_mask = y != base.IGNORE_INDEX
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

    total_len = base.round_up_to_multiple(2 * max(valid_lengths), pad_multiple)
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
                else base.IGNORE_INDEX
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


def main() -> None:
    # compute_block_diffusion_loss resolves this symbol from the base module at
    # runtime.  Replacing it preserves the rest of the proven sharded trainer.
    # Done here rather than at import so importing this module (e.g. from tests)
    # does not change the base trainer's batch layout.
    base.build_compact_batch = build_full_sequence_multispan_batch
    base.initialize_logger()
    base._rewrite_legacy_cli_args()
    base.logger.info("Done setting logger.")
    base.setup_env()
    base.log_host()
    base.logger.info("Done setting env.")

    cfg = base.BBQXLLMTrainerConf(
        tokenizer=base.TokenizerConf(),
        slurm=base.SlurmConf(),
        model=base.ModelConf(),
        optim=base.OptimConf(),
        valid=base.ValidConf(),
        diffusion=base.DiffusionConf(),
        blockdiff=base.BBQXLLMBlockDiffConf(),
        iter_type="arrow",
        iter_jsonl=base.SingleJSONLIteratorConfig(),
        iter_multi=base.MultiJSONLIteratorConfig(),
        iter_arrow=base.ArrowIteratorConfig(),
        iter_rollout_jsonl=base.RolloutJSONLIteratorConfig(),
        iter_multi_rollout_jsonl=base.MultiRolloutJSONLIteratorConfig(),
    )
    cfg = base.cfg_from_cli(cfg)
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
