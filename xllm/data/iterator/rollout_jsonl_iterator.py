"""
RolloutJSONLIterator / MultiRolloutJSONLIterator

RolloutJSONLIterator: reads a single .jsonl file where each line has:
  {"prompt": [{"role": "user", "content": "..."}],
   "rollouts": [{"text": "...assistant response..."}, ...]}

MultiRolloutJSONLIterator: mixes multiple such files by weight.
  data = "math.jsonl:1.0,logic.jsonl:1.0,coding.jsonl:1.0"
  At each step, samples which source to draw the next packed sequence from,
  then assembles batch_size sequences into a Batch.

Packing strategy (both classes): streaming concatenation.
  - Rollout tokens are appended to a buffer; when it reaches seq_len a sequence
    is emitted. Long rollouts are split across sequences; short ones are merged.
  - Only the final partial sequence of a finite epoch is right-padded.

Labels are -100 on prompt tokens; block-diffusion noise only touches responses.
Distributed assignment is by sample index (interleaved across ranks).
"""

import json
import os
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np

from xllm.data.iterator.base import Batch, DataIterator

PAD_LABEL = -100


class RolloutJSONLIterator(DataIterator):
    """
    Streams (prompt, rollout) pairs from a .jsonl file, packs them into
    fixed-length sequences, and yields Batch(x, y, mask) compatible with
    BBQ block-diffusion training loops.

    Packing behaviour mirrors ArrowIterator: sequences are filled to seq_len
    by concatenating rollouts; only the trailing partial sequence is padded.
    Distributed assignment is by sample index (interleaved across ranks).
    """

    def __init__(
        self,
        hf_tokenizer,          # transformers.AutoTokenizer (with apply_chat_template)
        data_file: str,
        batch_size: int,
        seq_len: int,
        pad_id: int,
        world_rank: int = 0,
        world_size: int = 1,
        infinite: bool = True,
        shuffle: bool = False,
        shuffle_seed: int = 42,
    ):
        assert os.path.isfile(data_file), f"data_file not found: {data_file}"
        self.hf_tokenizer = hf_tokenizer
        self.data_file = data_file
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.world_rank = world_rank
        self.world_size = world_size
        self.infinite = infinite

        # Pre-scan: build flat list of (line_byte_offset, rollout_idx) for every sample.
        # Memory cost is tiny (~24 bytes * N_samples).
        self._offsets: List[int] = []          # byte offset of the start of each line
        self._rollout_idxs: List[int] = []     # which rollout within that line

        with open(data_file, "rb") as f:
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                rollouts = obj.get("rollouts", [])
                for ri in range(len(rollouts)):
                    self._offsets.append(offset)
                    self._rollout_idxs.append(ri)

        total = len(self._offsets)
        # Each rank owns indices where (global_sample_idx % world_size) == world_rank
        self._rank_indices: List[int] = [i for i in range(total) if i % world_size == world_rank]

        if shuffle:
            rng = np.random.default_rng(shuffle_seed)
            perm = rng.permutation(len(self._rank_indices))
            self._rank_indices = [self._rank_indices[p] for p in perm]

        # position = index into self._rank_indices (rank-local cursor)
        self._pos: int = 0
        self._iter: Optional[Iterator[Batch]] = None

        print(
            f"[RolloutJSONLIterator] rank={world_rank}/{world_size} "
            f"total_samples={total} rank_samples={len(self._rank_indices)} "
            f"seq_len={seq_len} file={data_file}"
        )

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
        return [self._pos]

    def set_position(self, position: Optional[Union[List[int], List[Dict[str, Any]]]]):
        if position is not None:
            self._pos = position[0]
        self._iter = self._generate()

    def close(self):
        self._iter = None

    def dummy_batch(self, length: int) -> Batch:
        x = np.full((self.batch_size, length), fill_value=self.pad_id, dtype=np.int64)
        y = np.full((self.batch_size, length), fill_value=PAD_LABEL, dtype=np.int64)
        return Batch(x=x, y=y, mask=None)

    # ------------------------------------------------------------------
    # Internal generator
    # ------------------------------------------------------------------

    def _generate(self) -> Iterator[Batch]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []

        # Packing buffer: accumulates raw token lists until seq_len is reached
        buf_x: List[int] = []
        buf_y: List[int] = []

        pos = self._pos

        with open(self.data_file, "rb") as f:
            while True:
                if pos >= len(self._rank_indices):
                    if not self.infinite:
                        # Flush the last partial packed sequence (padded like ArrowIterator)
                        if buf_x:
                            pad = self.seq_len - len(buf_x)
                            x_arr = np.array(buf_x + [self.pad_id] * pad, dtype=np.int64)
                            y_arr = np.array(buf_y + [PAD_LABEL] * pad, dtype=np.int64)
                            xs.append(x_arr)
                            ys.append(y_arr)
                            buf_x, buf_y = [], []
                            if len(xs) == self.batch_size:
                                yield self._make_batch(xs, ys)
                                xs, ys = [], []
                        break
                    pos = 0

                self._pos = pos
                global_idx = self._rank_indices[pos]
                byte_offset = self._offsets[global_idx]
                rollout_idx = self._rollout_idxs[global_idx]
                pos += 1

                f.seek(byte_offset)
                raw = f.readline()
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                enc = self._encode_raw(obj, rollout_idx)
                if enc is None:
                    continue

                x_tok, y_tok = enc  # variable-length numpy arrays

                # Pack: stream tokens into buf, yield a packed sequence each time
                # buf is full. Long rollouts are split across multiple sequences.
                i = 0
                n = len(x_tok)
                while i < n:
                    space = self.seq_len - len(buf_x)
                    chunk = min(space, n - i)
                    buf_x.extend(x_tok[i: i + chunk].tolist())
                    buf_y.extend(y_tok[i: i + chunk].tolist())
                    i += chunk

                    if len(buf_x) == self.seq_len:
                        xs.append(np.array(buf_x, dtype=np.int64))
                        ys.append(np.array(buf_y, dtype=np.int64))
                        buf_x, buf_y = [], []

                        if len(xs) == self.batch_size:
                            yield self._make_batch(xs, ys)
                            xs, ys = [], []

    def _make_batch(self, xs: List[np.ndarray], ys: List[np.ndarray]) -> Batch:
        x_arr = np.stack(xs)   # [B, seq_len]
        y_arr = np.stack(ys)   # [B, seq_len]
        mask = y_arr != PAD_LABEL
        return Batch(x=x_arr, y=y_arr, mask=mask if mask.any() else None)

    def _encode_raw(self, obj: dict, rollout_idx: int):
        """
        Tokenize one (prompt, rollout) pair.
        Returns variable-length (input_ids, labels) numpy arrays, or None on error.
        No truncation or padding — the caller's packing loop handles length.
        """
        prompt_msgs = obj.get("prompt")
        rollouts = obj.get("rollouts", [])
        if not prompt_msgs or rollout_idx >= len(rollouts):
            return None

        rollout_text = rollouts[rollout_idx].get("text", "")
        if not rollout_text:
            return None

        full_msgs = list(prompt_msgs) + [{"role": "assistant", "content": rollout_text}]

        try:
            prompt_ids = self.hf_tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=True,
                add_generation_prompt=True,
            )
            full_ids = self.hf_tokenizer.apply_chat_template(
                full_msgs,
                tokenize=True,
                add_generation_prompt=False,
            )
        except Exception:
            return None

        if len(full_ids) <= len(prompt_ids):
            return None  # empty response

        p = len(prompt_ids)
        labels = [PAD_LABEL] * p + list(full_ids[p:])

        return (
            np.array(full_ids, dtype=np.int64),
            np.array(labels, dtype=np.int64),
        )

    def _iter_sequences(self) -> Iterator:
        """
        Yields one packed (x, y) sequence at a time — shape (seq_len,) each.
        Used by MultiRolloutJSONLIterator to mix sequences from multiple files.
        """
        buf_x: List[int] = []
        buf_y: List[int] = []
        pos = self._pos

        with open(self.data_file, "rb") as f:
            while True:
                if pos >= len(self._rank_indices):
                    if not self.infinite:
                        if buf_x:
                            pad = self.seq_len - len(buf_x)
                            yield (
                                np.array(buf_x + [self.pad_id] * pad, dtype=np.int64),
                                np.array(buf_y + [PAD_LABEL] * pad, dtype=np.int64),
                            )
                        return
                    pos = 0

                self._pos = pos
                global_idx = self._rank_indices[pos]
                byte_offset = self._offsets[global_idx]
                rollout_idx = self._rollout_idxs[global_idx]
                pos += 1

                f.seek(byte_offset)
                raw = f.readline()
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                enc = self._encode_raw(obj, rollout_idx)
                if enc is None:
                    continue

                x_tok, y_tok = enc
                i = 0
                n = len(x_tok)
                while i < n:
                    space = self.seq_len - len(buf_x)
                    chunk = min(space, n - i)
                    buf_x.extend(x_tok[i: i + chunk].tolist())
                    buf_y.extend(y_tok[i: i + chunk].tolist())
                    i += chunk

                    if len(buf_x) == self.seq_len:
                        yield (
                            np.array(buf_x, dtype=np.int64),
                            np.array(buf_y, dtype=np.int64),
                        )
                        buf_x, buf_y = [], []


def _parse_rollout_data(data: str) -> List[tuple]:
    """Parse "path:weight,path:weight,..." into [(path, weight), ...]."""
    items = []
    for part in data.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            path, weight = part.rsplit(":", 1)
            items.append((path.strip(), float(weight)))
        else:
            items.append((part, 1.0))
    assert items, f"No valid entries in data string: {data!r}"
    return items


class MultiRolloutJSONLIterator(DataIterator):
    """
    Mixes multiple rollout .jsonl files by weight at the sequence level.

    data = "math.jsonl:1.0,logic.jsonl:1.0,coding.jsonl:1.0"

    At each step, randomly picks which file to draw the next packed sequence
    from (weighted by the given weights), accumulates batch_size sequences,
    then yields a Batch. Each file is read by its own RolloutJSONLIterator,
    so packing (streaming concatenation) happens independently per file.
    """

    def __init__(
        self,
        hf_tokenizer,
        data: str,
        batch_size: int,
        seq_len: int,
        pad_id: int,
        world_rank: int = 0,
        world_size: int = 1,
        infinite: bool = True,
        shuffle: bool = True,
        shuffle_seed: int = 42,
    ):
        items = _parse_rollout_data(data)

        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pad_id = pad_id

        raw_weights = np.array([w for _, w in items], dtype=np.float64)
        self.weights = raw_weights / raw_weights.sum()

        self.sub_iters: List[RolloutJSONLIterator] = [
            RolloutJSONLIterator(
                hf_tokenizer=hf_tokenizer,
                data_file=path,
                batch_size=batch_size,
                seq_len=seq_len,
                pad_id=pad_id,
                world_rank=world_rank,
                world_size=world_size,
                infinite=infinite,
                shuffle=shuffle,
                shuffle_seed=shuffle_seed + i,
            )
            for i, (path, _) in enumerate(items)
        ]

        self.rng = np.random.RandomState(shuffle_seed + world_rank)
        self._seq_iters: Optional[List[Iterator]] = None
        self._iter: Optional[Iterator[Batch]] = None

    # ------------------------------------------------------------------
    # DataIterator interface
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Batch]:
        self._seq_iters = [it._iter_sequences() for it in self.sub_iters]
        self._iter = self._generate()
        return self

    def __next__(self) -> Batch:
        if self._iter is None:
            self.__iter__()
        return next(self._iter)

    def get_position(self) -> Optional[List]:
        return [it.get_position() for it in self.sub_iters]

    def set_position(self, position: Optional[List]):
        if position is not None:
            for it, pos in zip(self.sub_iters, position):
                it.set_position(pos)
        self._seq_iters = [it._iter_sequences() for it in self.sub_iters]
        self._iter = self._generate()

    def close(self):
        for it in self.sub_iters:
            it.close()
        self._iter = None

    def dummy_batch(self, length: int) -> Batch:
        x = np.full((self.batch_size, length), fill_value=self.pad_id, dtype=np.int64)
        y = np.full((self.batch_size, length), fill_value=PAD_LABEL, dtype=np.int64)
        return Batch(x=x, y=y, mask=None)

    # ------------------------------------------------------------------
    # Internal generator
    # ------------------------------------------------------------------

    def _generate(self) -> Iterator[Batch]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []

        while True:
            src = self.rng.choice(len(self.weights), p=self.weights)
            try:
                x, y = next(self._seq_iters[src])
            except StopIteration:
                break
            xs.append(x)
            ys.append(y)

            if len(xs) == self.batch_size:
                yield self._make_batch(xs, ys)
                xs, ys = [], []

    def _make_batch(self, xs: List[np.ndarray], ys: List[np.ndarray]) -> Batch:
        x_arr = np.stack(xs)
        y_arr = np.stack(ys)
        mask = y_arr != PAD_LABEL
        return Batch(x=x_arr, y=y_arr, mask=mask if mask.any() else None)
