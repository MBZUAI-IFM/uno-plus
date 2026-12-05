"""
ArrowIterator: reads pre-tokenized HuggingFace arrow shards for I-DLM training.

Expected shard schema:
  input_ids  (int32, seq_len)   — token ids
  labels     (int64, seq_len)   — -100 for prompt positions, token id for answer positions

Each row is already packed to a fixed length (e.g. 4095 for b3 data).
If target_seq_len > row length, the row is right-padded with pad_id / -100.
"""

import glob
import os
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np
import pyarrow.ipc as ipc

from xllm.data.iterator.base import Batch, DataIterator

PAD_LABEL = -100


class ArrowIterator(DataIterator):
    """
    Streams pre-tokenized arrow shards, yields Batch(x, y, mask) compatible
    with duo3's training loop.

    Shard assignment mirrors JSONLIterator:
      - world_size >= num_shards : multiple ranks share one shard (interleaved rows)
      - num_shards >= world_size : each rank owns a contiguous slice of shards
      - otherwise                : all ranks read all shards (interleaved rows)
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        target_seq_len: int,
        pad_id: int,
        world_rank: int = 0,
        world_size: int = 1,
        infinite: bool = True,
        shuffle_shards: bool = False,
        shuffle_seed: int = 0,
    ):
        self.batch_size = batch_size
        self.target_seq_len = target_seq_len
        self.pad_id = pad_id
        self.world_rank = world_rank
        self.world_size = world_size
        self.infinite = infinite

        all_shards = sorted(glob.glob(os.path.join(data_dir, "**/*.arrow"), recursive=True))
        if not all_shards:
            raise FileNotFoundError(f"No .arrow files found under {data_dir}")

        # Seeded shard-order shuffle: the dataset is written in source order, so
        # contiguous shards form distinct distribution "regimes". A deterministic
        # permutation (identical across ranks, reproducible on resume) interleaves
        # the regimes across the whole run, removing the regime-boundary level-shifts.
        if shuffle_shards:
            perm = np.random.default_rng(shuffle_seed).permutation(len(all_shards))
            all_shards = [all_shards[i] for i in perm]

        num_shards = len(all_shards)
        if world_size >= num_shards and world_size % num_shards == 0:
            ranks_per_shard = world_size // num_shards
            self._shards = [all_shards[world_rank // ranks_per_shard]]
            self._row_modulo = world_rank % ranks_per_shard
            self._row_stride = ranks_per_shard
        elif num_shards >= world_size and num_shards % world_size == 0:
            shards_per_rank = num_shards // world_size
            start = world_rank * shards_per_rank
            self._shards = all_shards[start : start + shards_per_rank]
            self._row_modulo = 0
            self._row_stride = 1
        else:
            self._shards = all_shards
            self._row_modulo = world_rank
            self._row_stride = world_size

        # position state: (shard_idx, global_row_idx_within_shard)
        self._shard_idx: int = 0
        self._row_idx: int = 0   # absolute row index within current shard

        self._iter: Optional[Iterator[Batch]] = None

    # ------------------------------------------------------------------
    # DataIterator interface
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Batch]:
        self._iter = self._generate()
        return self

    def __next__(self) -> Batch:
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter)

    def get_position(self) -> Optional[Union[List[int], List[Dict[str, Any]]]]:
        return [self._shard_idx, self._row_idx]

    def set_position(self, position: Optional[Union[List[int], List[Dict[str, Any]]]]):
        if position is not None:
            self._shard_idx, self._row_idx = position[0], position[1]
        self._iter = self._generate()

    def set_position_after_consumed(
        self, position: Optional[Union[List[int], List[Dict[str, Any]]]]
    ) -> Optional[List[int]]:
        """Resume after the last row recorded by legacy Arrow checkpoints."""
        if position is None:
            self.set_position(None)
            return None
        next_position = [int(position[0]), int(position[1]) + self._row_stride]
        self.set_position(next_position)
        return next_position

    def close(self):
        self._iter = None

    # ------------------------------------------------------------------
    # Internal generator
    # ------------------------------------------------------------------

    def _generate(self) -> Iterator[Batch]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []

        shard_idx = self._shard_idx
        resume_row = self._row_idx

        while True:
            if shard_idx >= len(self._shards):
                if not self.infinite:
                    break
                shard_idx = 0
                resume_row = 0

            shard_path = self._shards[shard_idx]
            abs_row = 0  # absolute row counter within this shard

            with open(shard_path, "rb") as f:
                reader = ipc.open_stream(f)
                while True:
                    try:
                        batch = reader.read_next_batch()
                    except StopIteration:
                        break

                    input_ids_col = batch.column("input_ids")
                    labels_col = batch.column("labels")

                    for i in range(batch.num_rows):
                        # distributed row filtering
                        if (abs_row % self._row_stride) != self._row_modulo:
                            abs_row += 1
                            continue
                        if abs_row < resume_row:
                            abs_row += 1
                            continue

                        self._shard_idx = shard_idx
                        self._row_idx = abs_row

                        x = np.array(input_ids_col[i].as_py(), dtype=np.int64)
                        y = np.array(labels_col[i].as_py(), dtype=np.int64)

                        # pad to target_seq_len if needed
                        cur_len = len(x)
                        if cur_len < self.target_seq_len:
                            pad = self.target_seq_len - cur_len
                            x = np.concatenate([x, np.full(pad, self.pad_id, dtype=np.int64)])
                            y = np.concatenate([y, np.full(pad, PAD_LABEL, dtype=np.int64)])
                        else:
                            x = x[: self.target_seq_len]
                            y = y[: self.target_seq_len]

                        xs.append(x)
                        ys.append(y)
                        abs_row += 1

                        if len(xs) == self.batch_size:
                            x_arr = np.stack(xs)   # [B, L]
                            y_arr = np.stack(ys)   # [B, L]
                            mask = (y_arr != PAD_LABEL)
                            yield Batch(
                                x=x_arr,
                                y=y_arr,
                                mask=mask if mask.any() else None,
                            )
                            xs, ys = [], []

            shard_idx += 1
            resume_row = 0
