from typing import cast, Optional, Tuple, Union, Iterator, List, Set, Any, Dict
from dataclasses import dataclass
from logging import getLogger
from queue import Empty, Full
from pathlib import Path
import os
import sys
import re
import multiprocessing as mp
import numpy as np
import random
from collections import deque
import logging
import copy

from xllm.data.iterator.base import Batch, DataIterator
from xllm.data.iterator.jsonl import (
    JSONLIterator,
    SequenceIterator,
    BestFitPackingSequenceIterator,
    SFTPackingSequenceIterator,
    serialize_rng_state,
    deserialize_rng_state,
)
from xllm.data.tokenizer import Tokenizer
from xllm.data.iterator.jsonl import RawSequenceIterator
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = getLogger()
Position = List[Optional[int]]


def _merge_seq_masks(bs, slen: int, mask_seqs: List[List[bool]]) -> Optional[np.ndarray]:
    assert len(mask_seqs) == bs
    assert all(len(m) == slen for m in mask_seqs)
    if all(all(m) for m in mask_seqs):
        return None
    mask = np.ones((bs, slen), dtype=bool)
    for i, m in enumerate(mask_seqs):
        if m is not None:
            mask[i] = mask_seqs[i]
    return mask


def _combine_seq_iterators(
    seq_iterators: List[Union[SequenceIterator, BestFitPackingSequenceIterator, SFTPackingSequenceIterator]],
    src_names: List[str],
    weights: np.ndarray,
    seq_len: int,
    batch_size: int,
    rng: np.random.RandomState,
) -> Iterator[Batch]:
    assert len(seq_iterators) == len(src_names) == len(weights)
    while True:
        tokens: List[List[int]] = []
        targets: List[List[int]] = []
        masks: List[List[bool]] = []
        srcs: List[str] = []
        padding_in_batch = 0
        truncation_in_batch = 0
        packing = False
        for _ in range(batch_size):
            src_id = rng.choice(len(weights), p=weights)
            next_tuple = next(seq_iterators[src_id])
            if len(next_tuple) == 5:
                packing = True
                _tokens, _targets, _mask, _padding_token_count, _truncation_bool = next_tuple
                padding_in_batch += _padding_token_count
                truncation_in_batch += 1 if _truncation_bool else 0
            else:
                _tokens, _targets, _mask = next_tuple
            assert len(_tokens) == len(_targets) == len(_mask) == seq_len
            tokens.append(_tokens)
            targets.append(_targets)
            masks.append(_mask)
            srcs.append(src_names[src_id])
        x_tokens = np.array(tokens)
        y_tokens = np.array(targets)
        assert x_tokens.shape == y_tokens.shape == (batch_size, seq_len)
        
        if packing:
            yield Batch(
                x=x_tokens,
                y=y_tokens,
                mask=_merge_seq_masks(batch_size, seq_len, masks),
                src_names=srcs,
                padding_ratio=padding_in_batch / (batch_size * seq_len),
                truncation_ratio=truncation_in_batch / batch_size,
            )
        else:
            yield Batch(
                x=x_tokens,
                y=y_tokens,
                mask=_merge_seq_masks(batch_size, seq_len, masks),
                src_names=srcs,
            )


@dataclass
class DataAssignment:
    path: str  # path of .jsonl file or its folder
    rank: int  # rank among workers on this file
    size: int  # number of workers on this file
    weight: float  # weight

    @property
    def name(self) -> str:
        if os.path.isdir(self.path):
            return Path(self.path).name
        else:
            return Path(self.path).parent.name

    def __post_init__(self):
        assert 0 <= self.rank < self.size
        assert self.weight > 0


def _assign_data(
    path: str, world_size: int,
) -> List[Tuple[str, int, int]]:
    """
    Given a directory, list .jsonl files, and assign one to a worker.
    """
    path = path.strip()
    assert os.path.isdir(path), path
    fnames = [x for x in os.listdir(path) if re.fullmatch(r".*chunk\.?\d+.*\.jsonl", x)]
    fpaths = [os.path.join(path, fname) for fname in sorted(fnames)]
    assert world_size % len(fpaths) == 0, (world_size, len(fpaths), path)
    n = world_size // len(fpaths)  # number of workers on the same file
    res = []
    for path in fpaths:
        for i in range(n):
            res.append((path, i, n))
    assert len(res) == world_size
    return res


def _get_data_assignment(
    data: str, world_rank: int, world_size: int,
) -> List[DataAssignment]:
    """
    `data` can be either of the form:
        - wiki
    or
        - wiki:2,ccnet:10,github:5
    In the second case, data weights can be arbitrary float values.
    Each data directory must contain a number of files that divides `world_size`.
    """
    assert len(data) > 0
    assert 0 <= world_rank < world_size

    # same folder for all workers
    if "," not in data:
        dirpath = data
        fpath, rank, size = _assign_data(dirpath, world_size)[world_rank]
        return [DataAssignment(fpath, rank, size, 1.0)]

    # otherwise, one folder per dataset
    assignment: List[DataAssignment] = []
    seen: Set[str] = set()
    for x in data.split(","):
        path, weight = x.split(":")
        assert path not in seen
        assert re.fullmatch(r"\d+(\.\d*)?", weight) and float(weight) > 0
        seen.add(path)
        fpath, rank, size = _assign_data(path, world_size)[world_rank]
        assignment.append(DataAssignment(fpath, rank, size, float(weight)))

    assert len(assignment) == len(data.split(","))
    return assignment


class MultiJSONLIterator(DataIterator):
    def __init__(
        self,
        tokenizer: Tokenizer,
        data: str,
        seq_len: int,
        batch_size: int,
        buffer_size: int,
        content_key: str,
        world_rank: int,
        world_size: int,
        multiprocess: bool,
        max_precompute: int,
        state_dump_freq: int,
        packing_type: str,
    ):
        # tokenizer
        self.tokenizer = tokenizer

        # main parameters
        self.data = data
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.content_key = content_key
        self.world_rank = world_rank
        self.world_size = world_size
        self.multiprocess = multiprocess
        self.max_precompute = max_precompute
        assert 0 <= world_rank < world_size
        self.state_counter = 0
        self.state_dump_freq = state_dump_freq
        self.packing_type = packing_type

        # data assigned to worker  / verify paths
        self.data_assignment = _get_data_assignment(
            data=data,
            world_rank=world_rank,
            world_size=world_size,
        )
        logger.info(
            f"Starting iteration on {str(self.data_assignment)} "
            f"({world_rank}/{world_size}) ..."
        )

        self.src_names = [x.name for x in self.data_assignment]
        assert len(self.src_names) == len(set(self.src_names)), self.src_names

        # check what is pretraining and instruct data
        self.n_pretrain = len([x for x in data.split(",") if x])
        self.iterators: Optional[List[JSONLIterator]] = None
        self.seq_iterators = None

        # data source weights
        self.weights = np.array([x.weight for x in self.data_assignment], dtype=np.float64)
        self.weights = self.weights / self.weights.sum()
        assert abs(self.weights.sum() - 1) < 1e-6 and min(self.weights) > 0, self.weights
        logger.info(f"Data source weights: {self.weights}")

        # random state for combined iterator
        self.combined_rng = np.random.RandomState((self.world_rank, self.world_size))

        # multiprocessing
        self.batch_queue: Optional[mp.Queue] = None
        self.state_queue: Optional[mp.Queue] = None
        self.mp_position: Optional[List[dict]] = None
        self.process: Optional[mp.process.BaseProcess] = None
        self.stop: Optional[mp.synchronize.Event] = None
        self.position: Optional[Union[List[int], List[Dict[str, Any]]]] = None

    def _init_multi_process(self) -> None:
        logger.info("Initializing multi process ...")
        assert self.multiprocess
        assert self.process is None
        ctx = mp.get_context("forkserver")
        self.stop = ctx.Event()
        self.batch_queue = ctx.Queue(maxsize=self.max_precompute)
        self.state_queue = ctx.Queue(maxsize=self.max_precompute)
        self.process = ctx.Process(
            name="iterator_multi",
            target=self._multiprocess_iterator,
        )
        assert self.process is not None
        self.process.start()

    def build_iterator(self) -> Iterator[Batch]:
        # Create iterators
        self.iterators = [
            JSONLIterator(
                fpath=x.path,
                world_rank=x.rank,
                world_size=x.size,
                infinite=True,
            )
            for x in self.data_assignment
        ]
        assert len(self.iterators) == self.n_pretrain

        # sequence iterators
        if self.packing_type == "sft_best_fit":
            self.seq_iterators: List[SFTPackingSequenceIterator] = [
                SFTPackingSequenceIterator(
                    iterator=iterator,
                    content_key=self.content_key,
                    tokenizer=self.tokenizer,
                    seq_len=self.seq_len,
                    buffer_size=self.buffer_size,
                    rng=np.random.RandomState((self.world_rank, self.world_size)),
                    src_name=src_name,
                )
                for iterator, src_name in zip(self.iterators, self.src_names)
            ]
        elif self.packing_type == "best_fit":
            self.seq_iterators: List[BestFitPackingSequenceIterator] = [
                BestFitPackingSequenceIterator(
                    iterator=iterator,
                    content_key=self.content_key,
                    tokenizer=self.tokenizer,
                    seq_len=self.seq_len,
                    buffer_size=self.buffer_size,
                    rng=np.random.RandomState((self.world_rank, self.world_size)),
                    src_name=src_name,
                )
                for iterator, src_name in zip(self.iterators, self.src_names)
            ]
        else:
            self.seq_iterators: List[SequenceIterator] = [
                SequenceIterator(
                    iterator=iterator,
                    content_key=self.content_key,
                    tokenizer=self.tokenizer,
                    slen=self.seq_len,
                    buffer_size=self.buffer_size,
                    rng=np.random.RandomState((self.world_rank, self.world_size)),
                )
                for iterator in self.iterators
            ]

        if self.position is not None:
            self._init_position(self.position, self.seq_iterators, self.iterators)

        return _combine_seq_iterators(
            seq_iterators=self.seq_iterators,
            src_names=self.src_names,
            weights=self.weights,
            seq_len=self.seq_len,
            batch_size=self.batch_size,
            rng=self.combined_rng,
        )

    def _init_position(
        self,
        position: Union[List[int], List[Dict[str, Any]]],
        seq_iterators: List[SequenceIterator],
        iterators: List[JSONLIterator],
    ) -> None:
        # Check if the position contains a full state of the dataloader
        if all([isinstance(elem, dict) for elem in position]):
            # We have a snapshot of the entire dataloader state
            # position should have a state for each of the sequence iterators, plus the MultiJSONLIterator state
            assert len(position) == len(seq_iterators) + 1

            position = cast(List[Dict[str, Any]], position)
            self._set_full_state(position)
        elif all([isinstance(elem, int) for elem in position]):
            assert len(position) == len(iterators)
            position = cast(List[int], position)

            # In this case, we are sure that the iterators would be of type JSONLIterator
            for x, pos in zip(iterators, position):
                x = cast(JSONLIterator, x)
                x.set_position(pos)  # `pos` can be int or None
        else:
            raise ValueError(
                "position must be either list of integers or a list of dictionaries."
            )

    def _multiprocess_iterator(self) -> None:
        iterator = self.build_iterator()
        assert (
            self.batch_queue is not None
            and self.stop is not None
            and self.state_queue is not None
        )
        try:
            batch: Optional[Batch] = None
            while not self.stop.is_set():
                if batch is None:
                    batch = next(iterator)
                    position = self._get_position()
                    self.state_counter += 1
                try:
                    self.batch_queue.put(batch, timeout=1)
                    if self.state_counter % self.state_dump_freq == 0:
                        self.state_queue.put(position, timeout=1)
                        self.state_counter = 0
                    batch = None
                except Full:
                    pass
        finally:
            self.stop.set()

    def multiprocess_iterator_loop(self) -> Iterator[Batch]:
        assert (
            self.batch_queue is not None
            and self.stop is not None
            and self.state_queue is not None
        )
        try:
            while not self.stop.is_set():
                try:
                    batch = self.batch_queue.get(timeout=1)
                    self.state_counter += 1
                    if self.state_counter % self.state_dump_freq == 0:
                        position = self.state_queue.get(timeout=1)
                        self.mp_position = position
                        self.state_counter = 0
                    yield batch
                except Empty:
                    pass
        finally:
            self.stop.set()

    def __iter__(self) -> Iterator[Batch]:
        if not self.multiprocess:
            return self.build_iterator()
        else:
            self._init_multi_process()
            return self.multiprocess_iterator_loop()

    def set_position(self, position: Optional[Union[List[int], List[Dict[str, Any]]]]):
        assert self.process is None  # if multiprocessing, position must be set before

        if position is None:
            return

        assert type(position) is list
        self.position = position

    def _set_full_state(self, states: List[Dict[str, Any]]):
        multi_jsonl_state = states.pop()
        self.combined_rng.set_state(deserialize_rng_state(multi_jsonl_state["combined_rng_state"]))

        for state, it in zip(states, self.seq_iterators):
            it.set_state(state)

    def _get_position(self) -> List[Dict[str, Any]]:
        return [it.get_state() for it in self.seq_iterators] + [
            {
                "combined_rng_state": serialize_rng_state(self.combined_rng),
            }
        ]

    def get_position(self) -> Optional[Union[List[int], List[Dict[str, Any]]]]:
        if self.multiprocess:
            assert self.state_counter == 0
            return self.mp_position
        else:
            return self._get_position()

    def close(self):
        if self.iterators is not None:
            for iterator in self.iterators:
                iterator.close()

        if self.process is not None:
            print(f"Attempting to close process nicely (I'm process {os.getpid()})")
            if self.stop is not None:
                self.stop.set()
            p = self.process
            p.join(timeout=5)
            if p.exitcode is None:
                print(f"Killing data process {p.pid} ...")
                p.kill()
            else:
                print(f"Data process {p.pid} exited with code {p.exitcode}")

class GlobalMixingIterator:
    def __init__(
        self,
        tokenizer: Any,
        iterators: List[Any],
        weights: List[float],
        packer: Any,
        batch_size: int,
        global_buffer_size: int = 2048, 
        world_rank: int = 0,
        enable_logging: str = "false",
        log_dir: str = "logs_data",
    ):
        self.tokenizer = tokenizer
        self.iterators = iterators
        self.weights = np.array(weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        
        self.packer = packer
        self.batch_size = batch_size
        self.global_buffer_size = global_buffer_size
        self.world_rank = world_rank
        
        self.enable_logging = (str(enable_logging).lower() == "true")
        self.log_dir = log_dir
        
        self.rng = np.random.RandomState(42 + world_rank)
        
        self.source_token_counts = np.ones(len(self.iterators), dtype=np.float64) * 1e-6
        self.batch_counter = 0
        self.leftovers = [] 
        
        self.active_iterators = []
        self.data_logger = None
        
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future_docs: Optional[Future] = None 
        
        self.current_refill_snapshot = None 
        
        self.last_packer_state = None      
        self.last_refill_snapshot = None   
        self.last_rng_state = None         
        self.last_snapshot_leftovers = []  
        
        self.current_cycle_new_generated_count = 0 

    def _init_iterators(self):
        self.active_iterators = [iter(it) for it in self.iterators]

    def _setup_rank_logger(self, log_dir, rank):
        os.makedirs(log_dir, exist_ok=True)
        l = logging.getLogger(f"DataSourceLogger_Rank{rank}")
        l.setLevel(logging.INFO)
        if not l.handlers:
            fh = logging.FileHandler(f"{log_dir}/rank_{rank}.log", mode='a')
            fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            l.addHandler(fh)
            l.propagate = False
        return l

    def _refill_logic(self) -> List[Dict]:
        new_buffer_items = []
        target_tokens = self.global_buffer_size * self.packer.seq_len
        current_tokens = 0
        
        if not self.active_iterators:
            return []

        while current_tokens < target_tokens:
            ratios = self.source_token_counts / (self.weights + 1e-9)
            source_idx = np.argmin(ratios)
            iterator = self.active_iterators[source_idx]
            
            try:
                doc_tokens, filename, line_idx = next(iterator)
                
                item = {
                    'tokens': doc_tokens, 
                    'src_id': int(source_idx),
                    'filename': str(filename), 
                    'line_idx': int(line_idx)
                }
                new_buffer_items.append(item)
                
                t_len = len(doc_tokens)
                current_tokens += t_len
                self.source_token_counts[source_idx] += t_len

            except StopIteration:
                self.source_token_counts[source_idx] = float('inf')
                if np.all(self.source_token_counts == float('inf')):
                    break
        
        return new_buffer_items

    def _submit_refill_task(self):
        self.current_refill_snapshot = {
            "source_token_counts": self.source_token_counts.copy(),
            "source_states": [it.get_state() for it in self.iterators]
        }
        self.future_docs = self.executor.submit(self._refill_logic)

    def _to_batch(self, batch_data: List[List[int]], padding_ratio: float, truncation_ratio: float) -> Batch:
        data = np.array(batch_data, dtype=np.int64)
        x = data[:, :-1]  
        y = data[:, 1:]  
        y_mask = (y != self.tokenizer.pad_id)
        x[~y_mask] = self.tokenizer.eos_id
        y[~y_mask] = self.tokenizer.eos_id
        return Batch(x=x, y=y, mask=y_mask, padding_ratio=padding_ratio, truncation_ratio=truncation_ratio)

    def __iter__(self) -> Iterator[Batch]:
        if self.enable_logging:
            self.data_logger = self._setup_rank_logger(self.log_dir, self.world_rank)
        
        self._init_iterators()
        
        if self.future_docs is None:
            self._submit_refill_task()

        while True:
            packed_batches = self.packer.get_batches(force_flush=False, min_fill_ratio=0.99)
            
            if not packed_batches and len(self.leftovers) < self.batch_size:
                new_docs = []
                
                if self.future_docs is not None:
                    new_docs = self.future_docs.result()
                    
                    if new_docs:
                        self.last_packer_state = self.packer.get_state()
                        self.last_rng_state = self.rng.get_state()
                        
                        self.last_snapshot_leftovers = list(self.leftovers)
                        
                        self.last_refill_snapshot = self.current_refill_snapshot

                    if not np.all(self.source_token_counts == float('inf')):
                        self._submit_refill_task()
                    else:
                        self.future_docs = None 

                if new_docs:
                    self.rng.shuffle(new_docs)
                    self.packer.add_docs(new_docs)
                    self.packer.process_packing()
                    
                    packed_batches = self.packer.get_batches(force_flush=False, min_fill_ratio=0.99)
                    
                    self.current_cycle_new_generated_count = len(packed_batches)
                else:
                    if self.future_docs is None and np.all(self.source_token_counts == float('inf')):
                        packed_batches = self.packer.get_batches(force_flush=True, min_fill_ratio=0.0)
                        self.current_cycle_new_generated_count = len(packed_batches)
                        if not packed_batches:
                            break 

            self.rng.shuffle(packed_batches)
            self.leftovers.extend(packed_batches)
            
            while len(self.leftovers) >= self.batch_size:
                batch_items = self.leftovers[:self.batch_size]
                self.leftovers = self.leftovers[self.batch_size:]
                
                total_padding = 0
                num_truncated = 0
                if batch_items and len(batch_items[0]) >= 5:
                    total_padding = sum(item[4] for item in batch_items)
                if batch_items and len(batch_items[0]) >= 6:
                    num_truncated = sum(item[5] for item in batch_items)
                
                total_tokens = self.batch_size * self.packer.seq_len
                pad_ratio = total_padding / total_tokens if total_tokens > 0 else 0.0
                trunc_ratio = num_truncated / self.batch_size if self.batch_size > 0 else 0.0

                if self.enable_logging and self.data_logger:
                    log_msg = f"Batch {self.batch_counter} | Pad: {pad_ratio:.2%} | Trunc: {trunc_ratio:.2%}:\n"
                    for seq_idx, item in enumerate(batch_items):
                        _, _, fnames, lines, pcnt, is_trunc = item
                        details = [f"{f}(L{l})" for f, l in zip(fnames, lines)]
                        p_info = f" [Pad:{pcnt}]" if pcnt > 0 else ""
                        t_info = " [T]" if is_trunc else ""
                        log_msg += f"  Seq {seq_idx}{p_info}{t_info}: [{', '.join(details)}]\n"
                    self.data_logger.info(log_msg)
                
                final_tokens = [item[0] for item in batch_items]
                batch_obj = self._to_batch(final_tokens, pad_ratio, trunc_ratio)
                
                self.batch_counter += 1
                yield batch_obj

    def get_position(self):
        if self.last_packer_state is None:
            return {
                "batch_counter": self.batch_counter,
                "is_early_stage": True, 
                "leftovers": self.leftovers, 
                "packer_state": self.packer.get_state(),
                "source_token_counts": self.source_token_counts,
                "source_states": [it.get_state() for it in self.iterators],
            }

        full_stream_len = len(self.last_snapshot_leftovers) + self.current_cycle_new_generated_count

        consumed_len = full_stream_len - len(self.leftovers)
        
        return {
            "batch_counter": self.batch_counter,
            "is_early_stage": False,
            "replay_packer_state": self.last_packer_state,
            "replay_rng_state": self.last_rng_state,
            "replay_refill_snapshot": self.last_refill_snapshot,
            "replay_snapshot_leftovers": self.last_snapshot_leftovers, 
            "replay_skip_items": consumed_len,
            "leftovers": [], 
            "prefetched_buffer": None 
        }

    def _saved_source_count(self, state) -> int:
        """Return the number of data sources stored in the checkpoint state."""
        if state.get("is_early_stage", False):
            sc = state.get("source_token_counts")
            if sc is not None:
                return len(sc)
            ss = state.get("source_states")
            if ss is not None:
                return len(ss)
        else:
            snap = state.get("replay_refill_snapshot", {})
            sc = snap.get("source_token_counts")
            if sc is not None:
                return len(sc)
            ss = snap.get("source_states")
            if ss is not None:
                return len(ss)
        return -1

    def set_position(self, state):
        if not state: return

        n_saved = self._saved_source_count(state)
        n_current = len(self.iterators)
        if n_saved != n_current and n_saved > 0:
            print(
                f"[Data] WARNING: checkpoint has {n_saved} data sources but current "
                f"config has {n_current}. Ignoring saved data iterator state "
                f"and starting data loading from scratch."
            )
            self.source_token_counts = np.ones(n_current, dtype=np.float64) * 1e-6
            self.active_iterators = [iter(it) for it in self.iterators]
            self.future_docs = None
            self._submit_refill_task()
            return

        self.batch_counter = state.get("batch_counter", 0)

        if state.get("is_early_stage", False):
            self.leftovers = state.get("leftovers", [])
            self.packer.set_state(state["packer_state"])
            self.source_token_counts = state["source_token_counts"]
            for it, s in zip(self.iterators, state["source_states"]):
                it.set_state(s)
            self.active_iterators = [iter(it) for it in self.iterators]
            self.future_docs = None
            self._submit_refill_task()
            return


        self.packer.set_state(state["replay_packer_state"])

        self.last_packer_state = copy.deepcopy(state["replay_packer_state"])
        self.last_rng_state = copy.deepcopy(state["replay_rng_state"])
        self.last_refill_snapshot = copy.deepcopy(state["replay_refill_snapshot"])
        self.last_snapshot_leftovers = copy.deepcopy(state.get("replay_snapshot_leftovers", []))

        self.rng.set_state(state["replay_rng_state"])
        
        snapshot = state["replay_refill_snapshot"]
        self.source_token_counts = snapshot["source_token_counts"] 
        for it, s in zip(self.iterators, snapshot["source_states"]):
            it.set_state(s)

        self.last_refill_snapshot = {
            "source_token_counts": self.source_token_counts.copy(),
            "source_states": copy.deepcopy([it.get_state() for it in self.iterators]),
        }
        self.active_iterators = [iter(it) for it in self.iterators]
        
        new_docs = self._refill_logic() 
        
        new_generated_batches = []
        if new_docs:

            self.rng.shuffle(new_docs) 
            
            self.packer.add_docs(new_docs)
            self.packer.process_packing()
            new_generated_batches = self.packer.get_batches(force_flush=False)


            self.rng.shuffle(new_generated_batches)
        
        old_tail = state.get("replay_snapshot_leftovers", [])
        full_stream = old_tail + new_generated_batches
        
        self.current_cycle_new_generated_count = len(new_generated_batches)
        
        skip_n = int(state["replay_skip_items"])
        
        if skip_n <= len(full_stream):
            self.leftovers = full_stream[skip_n:]
        else:
            print(f"[Critical Warning] Skip {skip_n} > Stream {len(full_stream)}. Resetting leftovers.")
            self.leftovers = []

        self.future_docs = None
        self._submit_refill_task()

    def close(self):
        self.executor.shutdown(wait=False)