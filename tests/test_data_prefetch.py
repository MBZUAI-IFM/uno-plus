"""PrefetchIterator: same batches, checkpoint positions name the last batch handed out."""

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
import torch

from xllm.data.iterator.mova_arrow import MoVAArrowIterator
from xllm.data.iterator.prefetch import PrefetchIterator, to_device


def _write_shards(tmp_path, n_shards=3, rows=5, seed=0):
    rng = np.random.default_rng(seed)
    for s in range(n_shards):
        ids, labels = [], []
        for _ in range(rows):
            n = int(rng.integers(4, 12))
            x = rng.integers(0, 50, size=n).tolist()
            y = [-100] * (n // 2) + x[n // 2:]
            ids.append(x)
            labels.append(y)
        table = pa.table({"input_ids": ids, "labels": labels})
        with open(tmp_path / f"shard-{s:06d}.arrow", "wb") as handle:
            with ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table)


def _make(tmp_path, rank=1, world=2):
    return MoVAArrowIterator(str(tmp_path), batch_size=2, seq_len=16, vocab_size=50, rank=rank, world_size=world)


@pytest.mark.parametrize("pin", [False, True])
def test_prefetch_matches_plain_and_resumes_exactly(tmp_path, pin):
    if pin and not torch.cuda.is_available():
        pin = False  # pin_memory needs a CUDA runtime
    _write_shards(tmp_path)
    plain = _make(tmp_path)
    pre = PrefetchIterator(_make(tmp_path), pin_memory=pin)
    assert pre.get_position() == plain.get_position()
    saved = None
    for step in range(9):  # crosses shard and epoch boundaries
        a, b = next(plain), next(pre)
        assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y)
        # The prefetch thread is already past this batch, yet the visible
        # position is the plain iterator's position after the same batch.
        assert pre.get_position() == plain.get_position()
        assert pre.consumed_tokens == plain.consumed_tokens
        if step == 4:
            saved = pre.get_position()
            expected_next = [next(plain) for _ in range(3)]
            plain.set_position(saved)
    pre.close()

    resumed = PrefetchIterator(_make(tmp_path))
    resumed.set_position(saved)
    for expected in expected_next:
        got = next(resumed)
        assert np.array_equal(got.x, expected.x) and np.array_equal(got.y, expected.y)
    resumed.close()


def test_to_device_without_pinned_is_plain_copy():
    a = np.arange(6, dtype=np.int64).reshape(2, 3)
    out = to_device(a, None, device="cpu")
    assert torch.equal(out, torch.from_numpy(a))
    assert to_device(None, None, device="cpu") is None
