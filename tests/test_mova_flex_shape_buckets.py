"""Hybrid split_len bucketing and the FlexAttention precompile shape enumeration."""
import random
from types import SimpleNamespace

import pytest
import torch

from trainers.mova import train_mova_xllm_lora_sharded_multispan as multi

base = multi.base
SEQ_LEN = 16384


def _cfg(fixed=0):
    return SimpleNamespace(
        block_size=2, previous_block_size=0, noise="uniform", fixed_padded_seq_len=fixed,
    )


def _batch(lengths, seq_len):
    x = torch.full((len(lengths), seq_len), -1, dtype=torch.long)
    y = torch.full_like(x, base.IGNORE_INDEX)
    for row, n in enumerate(lengths):
        x[row, :n] = 5
        y[row, :n] = 5
    return x, y


def _trainer_split(lengths, seq_len, pad_multiple, fixed=0):
    """total_len and split_len exactly as the training step computes them."""
    x, y = _batch(lengths, seq_len)
    packed = multi.build_full_sequence_multispan_batch(
        x, y, _cfg(fixed), 100, pad_multiple=pad_multiple,
    )
    total_len = packed["total_len"]
    row_lengths = tuple(packed["answer_lens"].tolist())
    split_len, ragged = base.hybrid_attention_split(row_lengths, total_len, fixed)
    return total_len, split_len, row_lengths, ragged


def test_split_len_is_bucketed_and_covers_rows():
    rng = random.Random(0)
    seq_len = 8192
    seen_splits = set()
    for _ in range(200):
        lengths = [rng.randint(1, seq_len) for _ in range(rng.randint(1, 3))]
        for pad in (128, 2048):
            total_len, split_len, rows, ragged = _trainer_split(lengths, seq_len, pad)
            assert all(n <= split_len for n in rows)
            assert all(2 * n <= total_len for n in rows)
            assert split_len <= total_len
            # Only bucket multiples (or the uniform half): never a 128-step value.
            assert split_len % base.SEQ_BUCKET == 0 or split_len == total_len // 2
            seen_splits.add(split_len)
    assert seen_splits <= {k * base.SEQ_BUCKET for k in range(1, seq_len // base.SEQ_BUCKET + 1)}


def test_split_len_with_fixed_padded_seq_len():
    total_len, split_len, rows, ragged = _trainer_split([100, 7], 512, 128, fixed=256)
    assert (total_len, split_len) == (512, 256)
    assert ragged == (100, 7)


def test_hybrid_split_len_rejects_rows_that_do_not_fit():
    with pytest.raises(ValueError):
        base.hybrid_split_len((300,), 512)
    # Capped at total_len // 2 when the layout is tighter than the bucket.
    assert base.hybrid_split_len((100,), 512) == 256


def test_uniform_batch_keeps_half_split():
    split_len, ragged = base.hybrid_attention_split((2048, 2048), 4096)
    assert (split_len, ragged) == (2048, None)


@pytest.mark.parametrize("pad_multiple", [128, 2048])
def test_warmup_shapes_bucketed_count(pad_multiple):
    shapes = base.flex_warmup_shapes(SEQ_LEN, _cfg(), pad_multiple)
    pairs = [(t, q) for t, q, _ in shapes]
    assert pairs == [(2 * k * base.SEQ_BUCKET, k * base.SEQ_BUCKET) for k in range(1, 9)]


def test_warmup_shapes_fixed_padded_seq_len():
    shapes = base.flex_warmup_shapes(SEQ_LEN, _cfg(fixed=SEQ_LEN), 2048)
    assert [(t, q) for t, q, _ in shapes] == [(2 * SEQ_LEN, SEQ_LEN)]


def test_warmup_shapes_cover_every_trainer_shape():
    rng = random.Random(1)
    seq_len = 6000  # not a bucket multiple, exercises the rounding edges
    for pad, fixed in ((128, 0), (2048, 0), (128, 6016)):
        shapes = base.flex_warmup_shapes(seq_len, _cfg(fixed), pad)
        pairs = {(t, q) for t, q, _ in shapes}
        for total, split, row in shapes:
            assert row <= split <= total and 2 * row <= total
        for _ in range(100):
            lengths = [rng.randint(1, seq_len) for _ in range(rng.randint(1, 3))]
            if rng.random() < 0.2:
                lengths = [lengths[0]] * len(lengths)
            total_len, split_len, _, _ = _trainer_split(lengths, seq_len, pad, fixed)
            assert (total_len, split_len) in pairs


def test_warmup_shapes_empty_without_closed_form(monkeypatch):
    monkeypatch.setattr(base, "compact_total_len", lambda *args: None)
    assert base.flex_warmup_shapes(SEQ_LEN, _cfg(), 128) == []


def test_precompile_is_noop_when_disabled():
    cfg = SimpleNamespace(blockdiff=SimpleNamespace(
        precompile_flex_shapes=False, hybrid_flash_flex_attention=True,
        compile_flex_attention=True,
    ))
    assert base.precompile_flex_attention(None, cfg, 0) == 0
    cfg.blockdiff.precompile_flex_shapes = True
    cfg.blockdiff.compile_flex_attention = False
    assert base.precompile_flex_attention(None, cfg, 0) == 0


def test_warm_flex_shape_runs_forward_backward_on_cpu():
    blockdiff = SimpleNamespace(sparse_block_mask=True, separate_full_blocks=True)
    shapes = base.flex_warmup_shapes(512, _cfg(), 128)
    assert [(t, q) for t, q, _ in shapes] == [(4096, 2048)]
    calls = []

    def eager_flex(q, k, v, block_mask, scale):
        calls.append((tuple(q.shape), tuple(k.shape), block_mask.seq_lengths))
        return multi.base.multihead_attention.flex_attention(
            q, k, v, block_mask=block_mask, scale=scale
        )

    # Shrunk shape so the eager (unfused) CPU path stays cheap.
    base.warm_flex_shape(512, 256, 100, [(2, 16, 0.25)], 2, 4, blockdiff,
                         torch.float32, torch.device("cpu"), eager_flex)
    assert calls == [((2, 2, 256, 16), (2, 2, 512, 16), (256, 512))]
