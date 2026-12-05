"""Input-aligned Arrow rows with exact next-row checkpoint cursors.

Unlike the historical duo3 iterator, positions name the NEXT global row,
not the last row yielded. Global row striding works with any shard count
and does not change the global examples consumed when DP size changes.

Rows are numbered globally and continuously across shards and epochs; data
parallel rank r reads rows r, r+W, r+2W, ... Every rank consumes the same
number of rows per optimizer step, so at a checkpoint all ranks share the
same global frontier F = next_row - rank: every row below F has been read by
exactly one rank and no row at or above F has. A resume at a different data
parallel size W' restarts rank r' at F + r', which continues the same global
row sequence with no repeats and no gaps.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.ipc as ipc

from .base import Batch, DataIterator


class MoVAArrowIterator(DataIterator):
    # set_position accepts a position saved at a different rank/world size.
    supports_resharded_resume = True

    def __init__(self, data_dir, batch_size, seq_len, vocab_size, rank=0, world_size=1,
                 shuffle_seed=42, shuffle_shards=False):
        self.paths = sorted(Path(data_dir).glob("*.arrow"))
        if not self.paths:
            raise FileNotFoundError(f"No Arrow shards in {data_dir}")
        if not 0 <= rank < world_size or batch_size <= 0:
            raise ValueError("Invalid Arrow batch/topology")
        if shuffle_shards:
            order = np.random.default_rng(shuffle_seed).permutation(len(self.paths))
            self.paths = [self.paths[i] for i in order]
        signatures = [(str(p), str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                      for p in self.paths]
        self.fingerprint = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()
        self.batch_size, self.seq_len, self.vocab_size = batch_size, seq_len, vocab_size
        self.rank, self.world_size = rank, world_size
        self.seed, self.shuffle = shuffle_seed, shuffle_shards
        self.epoch, self.next_row = 0, rank
        self.epoch_start = 0
        self.consumed_rows, self.consumed_tokens = 0, 0
        self._reader = None

    def __iter__(self):
        return self

    def _rows(self):
        while True:
            global_row = self.epoch_start
            for path in self.paths:
                with path.open("rb") as handle:
                    for batch in ipc.open_stream(handle):
                        end = global_row + batch.num_rows
                        while self.next_row < end:
                            i = self.next_row - global_row
                            if i < 0:
                                raise RuntimeError("Arrow cursor moved backwards")
                            x = np.asarray(batch.column("input_ids")[i].as_py(), dtype=np.int64)
                            y = np.asarray(batch.column("labels")[i].as_py(), dtype=np.int64)
                            active = y != -100
                            if not 0 < len(x) <= self.seq_len or x.shape != y.shape:
                                raise ValueError(f"Invalid Arrow row shape in {path}:{i}")
                            if not active.any() or np.any(x < 0) or np.any(x >= self.vocab_size):
                                raise ValueError(f"Invalid targets/token IDs in {path}:{i}")
                            if not np.array_equal(x[active], y[active]):
                                raise ValueError(f"Arrow labels are not input-aligned in {path}:{i}")
                            # Advance BEFORE yielding, including at shard boundaries.
                            self.next_row += self.world_size
                            self.consumed_rows += 1
                            self.consumed_tokens += len(x)
                            yield x, y
                        global_row = end
            if global_row == self.epoch_start:
                raise ValueError("Arrow dataset contains no rows")
            self.epoch += 1
            self.epoch_start = global_row

    def __next__(self):
        if self._reader is None:
            self._reader = self._rows()
        xs = np.full((self.batch_size, self.seq_len), -1, dtype=np.int64)
        ys = np.full_like(xs, -100)
        count = 0
        for i in range(self.batch_size):
            x, y = next(self._reader)
            xs[i, :len(x)], ys[i, :len(y)] = x, y
            count += len(x)
        return Batch(xs, ys, mask=None, padding_ratio=1-count/xs.size, truncation_ratio=0.0)

    def get_position(self):
        return dict(format="mova-arrow-next-row-v1", fingerprint=self.fingerprint,
                    rank=self.rank, world_size=self.world_size, seq_len=self.seq_len,
                    seed=self.seed, shuffle=self.shuffle, epoch=self.epoch,
                    epoch_start=self.epoch_start,
                    next_row=self.next_row,
                    global_next_row=self.next_row - self.rank,
                    consumed_rows=self.consumed_rows,
                    consumed_tokens=self.consumed_tokens)

    def set_position(self, position):
        """Restore a cursor, possibly saved at a different rank/world size.

        The dataset identity (format, fingerprint, seq_len, seed, shuffle) must
        match. rank/world_size may differ: the shared global frontier is
        recovered from ``global_next_row`` (or ``next_row - rank`` for
        positions written before that field existed) and this rank restarts at
        frontier + rank. The position should then come from a rank whose
        epoch_start does not lie past this rank's restart row; rank 0's
        position always qualifies because its cursor is the frontier itself.

        consumed_rows / consumed_tokens are per-rank counters. After a world
        size change they are rescaled by old/new world size, so they stay an
        approximate per-rank metric and are not used for positioning.
        """
        if position is None:
            return
        current = self.get_position()
        for key in ("format", "fingerprint", "seq_len", "seed", "shuffle"):
            if position.get(key) != current[key]:
                raise ValueError(f"Arrow resume mismatch for {key}")
        saved_rank = int(position["rank"])
        saved_world_size = int(position["world_size"])
        if not 0 <= saved_rank < saved_world_size:
            raise ValueError("Invalid Arrow resume topology")
        saved_next_row = int(position["next_row"])
        if "global_next_row" in position:
            frontier = int(position["global_next_row"])
            if frontier + saved_rank != saved_next_row:
                raise ValueError("Inconsistent Arrow resume cursor")
        else:
            frontier = saved_next_row - saved_rank
            if frontier < 0 or frontier % saved_world_size:
                raise ValueError("Invalid Arrow resume cursor")
        if frontier < 0:
            raise ValueError("Invalid Arrow resume cursor")
        next_row = frontier + self.rank
        epoch_start = int(position["epoch_start"])
        if next_row < epoch_start:
            raise ValueError(
                f"Arrow resume cursor {next_row} precedes the saved epoch start {epoch_start}; "
                "restore from rank 0's position when the world size changes"
            )
        consumed_rows = int(position["consumed_rows"])
        consumed_tokens = int(position["consumed_tokens"])
        if saved_world_size != self.world_size:
            scale = saved_world_size / self.world_size
            consumed_rows = int(round(consumed_rows * scale))
            consumed_tokens = int(round(consumed_tokens * scale))
        self.close()
        self.epoch, self.next_row = int(position["epoch"]), next_row
        self.epoch_start = epoch_start
        self.consumed_rows = consumed_rows
        self.consumed_tokens = consumed_tokens

    def close(self):
        if self._reader is not None:
            self._reader.close()
        self._reader = None
