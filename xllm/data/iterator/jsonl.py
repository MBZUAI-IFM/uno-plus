import json
from logging import getLogger
from typing import Optional, Union, Tuple, List, Dict, Iterator, Any
from copy import copy
import numpy as np
import torch
from collections import defaultdict, deque
import os
import glob

from xllm.data.iterator.base import Batch
from xllm.data.tokenizer import Tokenizer

logger = getLogger()
IGNORE_INDEX = -100

def serialize_rng_state(rng: np.random.RandomState) -> Dict[str, Any]:
    # RNG state is a dictionary containing the following fields:
    # the string ‘MT19937’.
    # a 1-D array of 624 unsigned integer keys. (stored in ['state']['key'])
    # an integer pos.
    # an integer has_gauss.
    # a float cached_gaussian.
    # Before calling set_state, we need to convert the list of 624 integer keys to a numpy array.

    rng_state = rng.get_state(legacy=False)
    rng_internal_state: Dict[str, Any] = rng_state["state"]
    assert rng_internal_state["key"].dtype == np.uint32
    rng_internal_state["key"] = rng_internal_state["key"].tolist()
    rng_state["state"] = rng_internal_state
    return rng_state


def deserialize_rng_state(rng_state: Dict[str, Any]) -> Dict[str, Any]:
    rng_internal_state: Dict[str, Any] = rng_state["state"]
    rng_internal_state["key"] = np.array(rng_internal_state["key"], dtype=np.uint32)
    rng_state["state"] = rng_internal_state
    return rng_state


class JSONLIterator:
    def __init__(
        self,
        fpath: str,
        world_rank: int = 0,
        world_size: int = 1,
        infinite: bool = False,
    ):
        self.fpath = fpath
        self.world_rank = world_rank
        self.world_size = world_size
        self.infinite = infinite

        if os.path.isdir(fpath):
            all_files = sorted(glob.glob(os.path.join(fpath, "*.jsonl")))
            if not all_files:
                raise FileNotFoundError(f"No .jsonl files found in directory: {fpath}")
        else:
            if not os.path.exists(fpath):
                 raise FileNotFoundError(f"File not found: {fpath}")
            all_files = [fpath]
        
        num_files = len(all_files)

        # Case A: More Ranks than Files (e.g. 4 Ranks, 2 Files -> Rank 0,1 read File 0; Rank 2,3 read File 1)
        if world_size >= num_files and world_size % num_files == 0:
            ranks_per_file = world_size // num_files
            my_file_index = world_rank // ranks_per_file
            self.files = [all_files[my_file_index]]
            self.modulo_rank = world_rank % ranks_per_file
            self.modulo_size = ranks_per_file
        
        # Case B: More Files than Ranks (e.g. 4 Ranks, 8 Files -> Rank 0 read File 0,1; Rank 1 read File 2,3; ...)
        elif num_files > world_size and num_files % world_size == 0:
            files_per_rank = num_files // world_size
            start_idx = world_rank * files_per_rank
            end_idx = start_idx + files_per_rank
            self.files = all_files[start_idx : end_idx]
            self.modulo_rank = 0
            self.modulo_size = 1
        
        # Case C: Files and Ranks are equal or not divisible (e.g. 3 Ranks, 5 Files -> all Ranks read all files)
        else:
            self.files = all_files
            self.modulo_rank = world_rank
            self.modulo_size = world_size

        self.current_file_idx = 0
        self.current_line_idx = 0 
        
        self.resume_byte_offset = 0 
        self.f = None

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[str, str, int]:
        while True:
            if self.f is None:
                if self.current_file_idx >= len(self.files):
                    if self.infinite:
                        self.current_file_idx = 0
                        self.current_line_idx = 0
                        self.resume_byte_offset = 0 
                    else:
                        raise StopIteration
                
                self.f = open(self.files[self.current_file_idx], "r", encoding="utf-8")
                
                if self.resume_byte_offset > 0:
                    self.f.seek(self.resume_byte_offset)
                    self.resume_byte_offset = 0 
                elif self.current_line_idx > 0:
                    for _ in range(self.current_line_idx):
                        self.f.readline()


            line = self.f.readline()
            
            if not line:
                self.f.close()
                self.f = None
                self.current_file_idx += 1
                self.current_line_idx = 0
                self.resume_byte_offset = 0
                continue

            self.current_line_idx += 1

            if (self.current_line_idx - 1) % self.modulo_size == self.modulo_rank:
                current_file_path = self.files[self.current_file_idx]
                filename = os.path.basename(current_file_path)
                return line, filename, self.current_line_idx
            else:
                continue

    def get_state(self) -> Dict[str, Any]:
        current_offset = 0
        if self.f is not None:
            try:
                current_offset = self.f.tell()
            except Exception:
                current_offset = 0
        
        return {
            "current_file_idx": self.current_file_idx,
            "current_line_idx": self.current_line_idx,
            "file_byte_offset": current_offset if self.f is not None else self.resume_byte_offset,
        }

    def set_state(self, state: Dict[str, Any]):
        self.current_file_idx = state["current_file_idx"]
        self.current_line_idx = state["current_line_idx"]
        self.resume_byte_offset = state.get("file_byte_offset", 0)

        if self.resume_byte_offset == 0 and self.current_line_idx > 0:            
            if self.current_file_idx < len(self.files):
                fpath = self.files[self.current_file_idx]
                try:
                    with open(fpath, "r", encoding="utf-8") as tmp_f:
                        for i in range(self.current_line_idx):
                            tmp_f.readline()           
                        self.resume_byte_offset = tmp_f.tell() 
                except Exception as e:
                    logger.error(f"Error when calculating byte offset for file {fpath}: {e}")
            else:
                logger.warning("Current file index exceeds available files when setting state.")

        if self.f is not None:
            self.f.close()
            self.f = None

class ValidJSONLIterator:
    def __init__(
        self,
        fpath: str,
        world_size: int,
        world_rank: int,
        infinite: bool,
    ):
        assert 0 <= world_rank < world_size, (world_rank, world_size)
        self.f = open(fpath, "r", encoding="utf-8")
        self.fpath = fpath
        self.world_size = world_size
        self.world_rank = world_rank
        self.line_num = 0
        self.iter = iter(self.gen(infinite))
        self.iter_id = 0

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self, infinite: bool) -> Iterator[Dict]:
        while True:
            logger.info(f"Starting iteration {self.iter_id} over {self.fpath} ...")
            self.iter_id += 1
            while True:
                line, self.line_num = self.f.readline(), self.line_num + 1
                if not line:
                    break
                if (self.line_num - 1) % self.world_size == self.world_rank:
                    try:
                        sample = json.loads(line)
                    except:
                        logger.error(
                            f"Error when trying to decode line {self.line_num} in {self.fpath}"
                        )
                    else:
                        yield sample
            if not infinite:
                break
            self.set_position(None)
        self.f.close()

    def set_position(self, position: Optional[int]):
        logger.warning(
            f"Setting JSONL position on {self.fpath} "
            f"({self.world_rank}/{self.world_size}): {position}"
        )
        if position is None:
            self.f.seek(0)
            self.line_num = 0
        else:
            assert type(position) is int
            self.f.seek(position)
            self.line_num = (
                self.world_rank + 1
            )  # restore value of line_num (modulo world_size)

    def get_position(self) -> Optional[int]:
        file_pos = self.f.tell()
        if file_pos == 0 and self.line_num == 0:
            return None
        assert (self.line_num - 1) % self.world_size == self.world_rank
        return file_pos

    def get_example_file(self):
        """
        Return the path to a sample file to infer the content key
        """
        return self.fpath

    def close(self):
        self.f.close()

class ShuffledJSONLIterator:
    def __init__(
        self,
        fpath: str,
        world_size: int,
        world_rank: int,
        infinite: bool,
    ):
        assert 0 <= world_rank < world_size, (world_rank, world_size)
        with open(fpath, "r", encoding="utf-8") as fin:
            data = fin.readlines()

        data = [json.loads(d) for d in data]
        for idx, d in enumerate(data):
            d["id"] = idx
        self.data = data
        self.indexes = list(range(len(self.data)))

        self.fpath = fpath
        self.world_size = world_size
        self.world_rank = world_rank
        self.line_num = 0

        self.iter_id = 0
        self.shuffle()
        self.iter = iter(self.gen(infinite))

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self, infinite: bool) -> Iterator[Dict]:
        while True:
            logger.info(f"Starting iteration {self.iter_id} over {self.fpath} ...")
            self.iter_id += 1
            indices = self.indexes[
                : (len(self.indexes) // self.world_size) * self.world_size
            ]
            indices = indices[self.line_num :]
            for idx in indices:
                self.line_num += 1
                if (self.line_num - 1) % self.world_size == self.world_rank:
                    yield self.data[idx]
            if not infinite:
                break
            self.set_position(None)
            self.shuffle()

    def set_position(self, position: Optional[int]):
        logger.warning(
            f"Setting JSONL position on {self.fpath} "
            f"({self.world_rank}/{self.world_size}): {position}"
        )
        if position is None:
            self.line_num = 0
        else:
            assert type(position) is int
            self.line_num = position

    def get_position(self) -> Optional[int]:
        return self.line_num

    def shuffle(self):
        g = torch.Generator()
        g.manual_seed(42 + self.iter_id)
        self.indexes = torch.randperm(len(self.indexes), generator=g).tolist()

    def close(self):
        pass


def batch_iterator(
    jsonl_iterator: Union[JSONLIterator, ShuffledJSONLIterator],
    content_key: str,
    tokenizer: Tokenizer,
    seq_len: int,
    batch_size: int,
    buffer_size: int,
    keep_tail: bool = False,
) -> Iterator[Batch]:
    """
    Take as input a JSONLIterator and return an iterator of batches.
    """
    n_buffer_toks = buffer_size * seq_len * batch_size
    tokens: List[int] = []
    for sample in jsonl_iterator:
        assert len(tokens) <= n_buffer_toks
        toks = tokenizer.encode(sample if content_key == "NULL" else sample[content_key], bos=True, eos=True)
        tokens.extend(toks)
        while len(tokens) > n_buffer_toks:
            x = np.array(tokens[:n_buffer_toks]).reshape(batch_size, -1)
            y = np.array(tokens[1:n_buffer_toks + 1]).reshape(batch_size, -1)
            tokens = tokens[n_buffer_toks:]
            assert x.shape[1] == buffer_size * seq_len
            assert y.shape[1] == buffer_size * seq_len
            for i in range(buffer_size):
                a, b = i * seq_len, (i + 1) * seq_len
                yield Batch(x=x[:, a:b], y=y[:, a:b])

    if len(tokens) > 0:
        num_seqs = (len(tokens) - 1) // seq_len
        num_batches = num_seqs // batch_size
        batched_tokens = np.array(tokens[:num_seqs * seq_len + 1])
        tail_tokens = tokens[num_seqs * seq_len:]

        for i in range(num_batches):
            start = i * batch_size * seq_len
            end = (i + 1) * batch_size * seq_len
            yield Batch(
                x=batched_tokens[start:end].reshape(batch_size, seq_len),
                y=batched_tokens[start + 1:end + 1].reshape(batch_size, seq_len),
            )

        if num_batches * batch_size < num_seqs:
            start = num_batches * batch_size * seq_len
            yield Batch(
                x=batched_tokens[start:-1].reshape(-1, seq_len),
                y=batched_tokens[start + 1:].reshape(-1, seq_len),
            )

        if keep_tail and len(tail_tokens) > 1:
            assert len(tail_tokens) <= seq_len
            tail_x, tail_y, tail_mask = pad_one_sequence(tail_tokens, seq_len, tokenizer.pad_id, tokenizer.eos_id)
            yield Batch(
                x=tail_x.reshape(1, seq_len),
                y=tail_y.reshape(1, seq_len),
                mask=tail_mask.reshape(1, seq_len)
            )


def pad_one_sequence(tokens: List[int], seq_len: int, pad_id: int, eos_id: int):
    x = np.array(tokens[:-1] + [pad_id] * (seq_len - len(tokens) + 1))
    y = np.array(tokens[1:] + [pad_id] * (seq_len - len(tokens) + 1))
    y_mask = (y != pad_id)
    x[~y_mask] = eos_id
    y[~y_mask] = eos_id
    return x, y, y_mask


class SequenceIterator:
    """
    Wraps a JSONLIterator and returns an iterator over token sequences.
    To enable reloading, we do the following steps -

    1. Keep track of the current sample of the wrapped JSONLIterator.
    2. Keep track of how many sequences we have consumed so far from this Sequence Iterator.

    During reloading -
    1. If we have picked up all sequences from the SequenceIterator, we just iterate over the next sample from JSONLIterator
        (i.e. just reload the state and proceed as usual).
    2. If we haven't picked up all sequences from the SequenceIterator, we set the JSONLIterator state to the sample we were processing.
        And then fast forward the Iterator to ignore already processed sequences.
    """

    def __init__(
        self,
        iterator: JSONLIterator,
        content_key: str,
        tokenizer: Tokenizer,
        slen: int,
        buffer_size: int,
        rng: np.random.RandomState,
    ):
        self.tokenizer = tokenizer
        self.iterator = iterator
        self.content_key = content_key
        self.iter = iter(self.gen())
        self.tokens: List[int] = []
        self.mask: List[bool] = []
        self.buffer_size = buffer_size
        self.slen = slen
        self.n_buffer_toks = buffer_size * slen
        self.rng = rng
        self._persist_sample_state()

    def _persist_sample_state(self):
        self.current_jsonl_sample_processed_sequences_count = 0
        self.current_iterator_position = self.iterator.get_position()
        self.current_sample_rng = serialize_rng_state(self.rng)
        self.current_tokens = copy(self.tokens)
        self.current_mask = copy(self.mask)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self):
        do_persist_state = False
        for sample in self.iterator:
            assert len(self.tokens) <= self.n_buffer_toks

            _tokens = self.tokenizer.encode(
                sample if self.content_key == "NULL" else sample[self.content_key],
                bos=True,
                eos=True
            )
            _mask = [True] * len(_tokens)

            assert len(_tokens) == len(_mask)
            self.tokens.extend(_tokens)
            self.mask.extend(_mask)

            while len(self.tokens) > self.n_buffer_toks:
                x_tokens = np.array(self.tokens[:self.n_buffer_toks]).reshape(self.buffer_size, self.slen)
                y_tokens = np.array(self.tokens[1:self.n_buffer_toks + 1]).reshape(self.buffer_size, self.slen)
                y_mask = np.array(self.mask[1:self.n_buffer_toks + 1]).reshape(self.buffer_size, self.slen)

                self.tokens = self.tokens[self.n_buffer_toks:]
                self.mask = self.mask[self.n_buffer_toks:]

                seq_tokens: List[List[int]] = x_tokens.tolist()
                tgt_tokens: List[List[int]] = y_tokens.tolist()
                tgt_mask: List[List[bool]] = y_mask.tolist()

                assert len(seq_tokens) == len(tgt_tokens) == len(tgt_mask) == self.buffer_size

                if len(seq_tokens) > 0:
                    do_persist_state = True

                for idx in self.rng.permutation(len(seq_tokens)):
                    assert len(seq_tokens[idx]) == len(tgt_tokens[idx]) == self.slen
                    self.current_jsonl_sample_processed_sequences_count += 1
                    yield seq_tokens[idx], tgt_tokens[idx], tgt_mask[idx]

            # We are done processing all sequences from this JSONL sample.
            # Persist the state of the JSONL iterator, so that we can resume from this sample again.
            if do_persist_state:
                self._persist_sample_state()
                do_persist_state = False

    def set_state(
        self,
        state: Dict[str, Any],
    ):
        self.iterator.set_position(state["position"])
        self.rng.set_state(deserialize_rng_state(state["rng_state"]))
        self.tokens = state["tokens"]
        self.mask = state["mask"]
        self._persist_sample_state()

        # Fast forward the iterator to skip already processed sequences.
        for _ in range(state["current_jsonl_sample_processed_sequences_count"]):
            next(self.iter)

    def get_state(self):
        return {
            "position": self.current_iterator_position,
            "rng_state": self.current_sample_rng,
            "current_jsonl_sample_processed_sequences_count": self.current_jsonl_sample_processed_sequences_count,
            # Need to make a copy, otherwise get and set will tie self.tokens of both SequenceIterator unintendedly.
            "tokens": copy(self.current_tokens),
            "mask": copy(self.current_mask),
        }

class RawSequenceIterator:
    def __init__(
        self,
        jsonl_iterator: JSONLIterator,
        tokenizer: Tokenizer,
        content_key: str = "text",
    ):
        self.iterator = jsonl_iterator
        self.tokenizer = tokenizer
        self.content_key = content_key
        self.iterator_iter = iter(jsonl_iterator) 

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[List[int], str, int]: 
        while True:
            try:
                line, filename, line_idx = next(self.iterator_iter)
            except StopIteration:
                raise StopIteration

            try:
                data = json.loads(line)
                text = data.get(self.content_key, "")
            except Exception:
                logger.error(
                    f"Error when trying to decode line {line_idx} in {filename}"
                )
                continue

            if not text:
                continue

            tokens = self.tokenizer.encode(text, bos=True, eos=True)
            
            return tokens, filename, line_idx

    def get_state(self):
        return self.iterator.get_state()

    def set_state(self, state):
        self.iterator.set_state(state)
        self.iterator_iter = iter(self.iterator)

def tokenize_multiturn(sample, tokenizer, content_key="value") -> Dict[str, Any]:
    """
    Enhanced version that can optionally include end tokens in loss computation. The template will look like this (llama3+chatML style)
    <bos>
        <|im_start|>system\n{}<|im_end|>\n
        <|im_start|>user\n{}<|im_end|>\n
        <|im_start|>assistant\n{}<|im_end|>\n
        <|im_start|>user\n{}<|im_end|>\n
        <|im_start|>assistant\n{}<|im_end|>\n
        ...
    <eos>
    We need to use a different token for <|im_end|> and <eos> because the way we implement cross boundary attention relies on <eos> token.
    Args:
        sample: A json sample. Contains a list of conversation, optionally multi-turn. System prompt is optional. Each is a dict keyed by "role" and "value
        tokenizer: The tokenizer to use
        content_key: Key to get content in each conversation turn.
    """
    input_ids = [tokenizer.bos_id]
    labels = [tokenizer.bos_id]

    # Optional system prompt
    if "system" in sample:
        sys_msg = sample["system"]
        sys_msg = f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        sys_tokens = tokenizer.encode(sys_msg, bos=False, eos=False)
        input_ids.extend(sys_tokens)
        labels.extend([IGNORE_INDEX] * len(sys_tokens))  # No loss calculation on these tokens

    conversations = sample.get("conversations", [])
    assert len(conversations) % 2 == 0
    for turn_idx in range(0, len(conversations), 2):
        human_msg = conversations[turn_idx][content_key]
        assistant_msg = conversations[turn_idx + 1][content_key]
        assert conversations[turn_idx]["from"] == "human"
        assert conversations[turn_idx]["from"] == "assistant"
        # Build turn text
        to_be_masked_text = f"<|im_start|>user\n{human_msg}<|im_end|>\n<|im_start|>assistant\n"  # No loss calculation on these tokens
        response_text = f"{assistant_msg}<|im_end|>\n"
        prompt_tokens = tokenizer.encode(to_be_masked_text, bos=False, eos=False)
        response_tokens = tokenizer.encode(response_text, bos=False, eos=False)
        input_ids.extend(prompt_tokens + response_tokens)
        labels.extend([IGNORE_INDEX] * len(prompt_tokens) + response_tokens)

    input_ids.append(tokenizer.eos_id)
    labels.append(tokenizer.eos_id)
    return {
        "input_ids": input_ids,
        "labels": labels,
    }

class BestFitBuffer:
    # Currently only no-truncation mode is implemented. Turns out no-truncation mode is good enough because we only
    # have <1% padding ratio as long as documens are mixed length wise.
    # No-truncation mode, most suitable for SFT, compared with naive SFT data loading, this 
    # packing algorithm has less padding, also zero truncations.
    
    def __init__(self, max_bin, seq_len):
        if max_bin <=0 or seq_len <= 0:
            raise ValueError
        self.max_bin = max_bin
        self.seq_len = seq_len
        # Temporarily hold doc tuples (doc_id, doc_len, next_token) that are not added to the best fit buffer yet.
        self.tmp_docs = []
        # Total length of temporary docs in tmp_docs list.
        self.total_tmp_len = 0
        # Initialize all other variables
        self._reset()


    def _reset(self):
        # Id of the next empty bin. If the current bin is filled, we need to create a new empty bin.
        self.next_bin_id = 0
        # Indicate if the best fit buffer is ready for the caller to fetch bins from bin2docs.
        self.ready = False
        # For the k-th leaf node, it has a value of either k or 0, meaning either at least one seq with remaining spaces == k is available or not.
        # For any non-leaf node, its value is the max of its both children.
        # We use array to represent the full binary tree. Number of leaf node is seq_len. Prepend a dummy node at front of the array for easier idx computation.
        self.tree = [0] * (self.seq_len * 2)
        self.tree[0] = None
        # Key: remaining spaces, value: list of bin ids.
        self.space2bin = defaultdict(deque)
        # Key: bin id, value: list of tuples (doc_id, doc_len, next_token).
        self.bin2docs = defaultdict(list)
        # Initialize. We always have a new empty seq ready to use.
        self._tree_update(self.seq_len, self.seq_len)

        
    def _tree_update(self, k, target):
        """Update the tree so that the bin with k remaining spaces is updated to k or 0.

        Args:
            k (int): Bin with k remainding spaces. Ranges from 1 to seq_len.
            target (int): Remaining spaces for the bin, must be either k (available) or 0 (unavailable).
        """
        if k < 1 or k > self.seq_len:
            raise ValueError
        if target != k and target != 0:
            raise ValueError
        assert target == k or target == 0
        n = len(self.tree)
        # Convert k to actual leaf node idx in the array.
        leaf_idx = n // 2 - 1 + k
        if self.tree[leaf_idx] == target:
            return
        # Update the leaf node.
        self.tree[leaf_idx] = target
        # Bubble up. Maintain the property that any node is the max of its both children.
        i = leaf_idx // 2
        while i > 0:
            left_child = i * 2
            right_child = i * 2 + 1
            self.tree[i] = max(self.tree[left_child], self.tree[right_child])
            i = i // 2

    def _best_fit_add(self, doc_id, doc_len, next_token):
        """Given the doc, add it to the best fit bin.

        Args:
            doc_id (str): Id of the document.
            doc_len (int): Length of the document.
            next_token (int): The first token in the next chunk. If it exists, it also means there's a truncation.
        Returns:
            A bool to indicate if the doc is successfully added or not.
        """
        if doc_len <= 0 or doc_len > self.seq_len:
            raise ValueError

        # Look for best fit, meaning looking for smaller bins (left child) first.
        i = 1
        while i < len(self.tree) // 2:
            left_child = i * 2
            right_child = i * 2 + 1
            if doc_len <= self.tree[left_child]:
                i = left_child
            else:
                i = right_child
        assert len(self.tree) // 2 <= i < len(self.tree)
        
        # Found the target. We should put this doc into the bin with this many remaining_spaces.
        # Next we need to find the target_bin_id.
        remaining_spaces = self.tree[i]
        assert remaining_spaces >= doc_len
        if remaining_spaces == self.seq_len:
            if self.next_bin_id == self.max_bin:
                return False
            # Empty bin is always ready.
            target_bin_id = self.next_bin_id
            self.next_bin_id += 1
        else:
            # Find the first bin with this many remaining spaces. Remove a bin.
            target_bin_id = self.space2bin[remaining_spaces].popleft()
            # Clean up.
            if len(self.space2bin[remaining_spaces]) == 0:
                self.space2bin.pop(remaining_spaces)
                self._tree_update(remaining_spaces, 0)

        # Put current doc into the destination bin.
        self.bin2docs[target_bin_id].append((doc_id, doc_len, next_token))
        # A bin with new_remaining_spaces is now available, because the bin it's not entirely consumed.
        new_remaining_spaces = remaining_spaces - doc_len
        if new_remaining_spaces != 0:
            self.space2bin[new_remaining_spaces].append(target_bin_id)
            self._tree_update(new_remaining_spaces, new_remaining_spaces)
        return True

    
    def _tmp_docs_full(self):
        """Move docs from the buffer area (tmp_docs) to bins (bins2docs) and make them packed.

        First, sort the docs in the buffer area, longest docs first. Then apply _best_fit_add() one by one
        until the bins are full. At this point, a few docs in the buffer area are left.
        Note it's possible that we call put() after the BestFitBuffer is ready (bins are full). We would like
        to skip the redundant sorting and no-op _best_fit_add() with an early return.
        """
        if self.ready:
            return

        # Sort by descending doc_len (-x[1]) and then ascending doc_id (x[0]).
        def sort_key(s):
            doc_id, doc_len, _ = s
            parts = doc_id.split('_')
            main_idx = int(parts[0])
            chunk_idx = int(parts[1]) if len(parts) > 1 else -1  # -1 for strings without underscore
            return (-doc_len, main_idx, chunk_idx)
        self.tmp_docs.sort(key=sort_key)
        
        unused_tmp_docs = []
        for i, (doc_id, doc_len, next_token) in enumerate(self.tmp_docs):
            if not self._best_fit_add(doc_id, doc_len, next_token):
                # The doc isn't successfully added to the bins.
                unused_tmp_docs.append(self.tmp_docs[i])

        # Keep unused docs.
        self.tmp_docs = unused_tmp_docs
        # Keep track of its corresponding total_tmp_len.
        self.total_tmp_len = sum(x[1] for x in self.tmp_docs)
        self.ready = True


    def put(self, doc_id, doc_len, next_token):
        """Put a document into the best fit buffer.

        Args:
            doc_id (str): Id of the document.
            doc_len (int): Length of the document.
            next_token (int): The first token in the next chunk. If it exists, it also means there's a truncation.
        """
        if doc_len <= 0:
            raise ValueError

        if doc_len <= self.seq_len:
            self.tmp_docs.append((doc_id, doc_len, next_token))
        else:
            raise ValueError("Each doc put into the buffer must have a length <= seq_len. Chunk it first")

        # Check if tmp_docs is full.
        self.total_tmp_len += doc_len
        if self.total_tmp_len >= self.max_bin * self.seq_len:
            self._tmp_docs_full()

    def is_ready(self):
        """Return the readyness of this best fit buffer."""
        return self.ready

    def get_packed_bins(self):
        """Fetch a copy of bin2docs dict.
        
        This should get called only when the buffer is ready, otherwise it returns None.
        """
        if self.is_ready():
            bin2docs = copy(self.bin2docs)
            self._reset()
            return bin2docs
        return None

    def get_state(self):
        """Get the current state of the buffer for serialization.
        
        Returns:
            Dict containing all the buffer state that needs to be persisted.
        """
        # Convert defaultdict and deque objects to regular dicts and lists for serialization
        space2bin_serializable = {}
        for space, bin_queue in self.space2bin.items():
            space2bin_serializable[space] = list(bin_queue)
        
        bin2docs_serializable = {}
        for bin_id, doc_list in self.bin2docs.items():
            bin2docs_serializable[bin_id] = list(doc_list)
        
        return {
            "next_bin_id": self.next_bin_id,
            "tmp_docs": list(self.tmp_docs),  # Make a copy for serialization
            "total_tmp_len": self.total_tmp_len,
            "ready": self.ready,
            "tree": list(self.tree),  # Make a copy for serialization
            "space2bin": space2bin_serializable,
            "bin2docs": bin2docs_serializable,
        }

    def set_state(self, state):
        """Restore the buffer state from a serialized state.
        
        Args:
            state: Dict containing the buffer state to restore.
        """
        self.next_bin_id = state["next_bin_id"]
        self.tmp_docs = list(state["tmp_docs"])
        self.total_tmp_len = state["total_tmp_len"]
        self.ready = state["ready"]
        self.tree = list(state["tree"])
        
        # Restore defaultdict and deque objects
        self.space2bin = defaultdict(deque)
        for space, bin_list in state["space2bin"].items():
            self.space2bin[space] = deque(bin_list)
        
        self.bin2docs = defaultdict(list)
        for bin_id, doc_list in state["bin2docs"].items():
            self.bin2docs[bin_id] = list(doc_list)

class BestFitPackingSequenceIterator:
    """
    Wraps a JSONLIterator and returns an iterator over token sequences.
    To enable reloading, we do the following steps -

    1. Keep track of the current sample of the wrapped JSONLIterator.
    2. Keep track of how many sequences we have consumed so far from this Sequence Iterator.

    During reloading -
    1. If we have picked up all sequences from the SequenceIterator, we just iterate over the next sample from JSONLIterator
        (i.e. just reload the state and proceed as usual).
    2. If we haven't picked up all sequences from the SequenceIterator, we set the JSONLIterator state to the sample we were processing.
        And then fast forward the Iterator to ignore already processed sequences.

    This is for pre-training.
    """

    def __init__(
        self,
        iterator: JSONLIterator,
        content_key: str,
        tokenizer: Tokenizer,
        seq_len: int,
        buffer_size: int,
        rng: np.random.RandomState,
        src_name: str,
    ):
        self.tokenizer = tokenizer
        self.iterator = iterator
        self.content_key = content_key
        self.iter = iter(self.gen())
        self.tokens: List[int] = []
        self.mask: List[bool] = []
        self.buffer_size = buffer_size
        self.seq_len = seq_len
        self.n_buffer_toks = buffer_size * seq_len
        self.rng = rng
        self.src_name = src_name

        self.global_doc_id = 0
        self.buffer = BestFitBuffer(buffer_size, seq_len)
        # Key value pair is <doc_id:str, (_tokens, _mask)>
        self.docs = {}
        self._persist_sample_state()

    def _persist_sample_state(self):
        self.current_jsonl_sample_processed_sequences_count = 0
        self.current_iterator_position = self.iterator.get_position()
        self.current_sample_rng = serialize_rng_state(self.rng)
        self.current_tokens = copy(self.tokens)
        self.current_mask = copy(self.mask)
        self.current_global_doc_id = self.global_doc_id
        # Persist buffer and docs for correct state restoration
        self.current_buffer_state = self.buffer.get_state()
        self.current_docs = copy(self.docs)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self):
        do_persist_state = False
        for sample in self.iterator:
            assert len(self.tokens) <= self.n_buffer_toks
 
            _tokens = self.tokenizer.encode(
                sample if self.content_key == "NULL" else sample[self.content_key],
                bos=True,
                eos=True
            )
            doc_len = len(_tokens)
            _mask = [True] * doc_len

            if doc_len > self.seq_len:
                # If the doc is too long, need to chunk first.
                num_chunks = doc_len // self.seq_len
                last_chunk_size = doc_len % self.seq_len
                for i in range(num_chunks):
                    start = i * self.seq_len
                    end = (i+1) * self.seq_len
                    self.docs[f"{self.global_doc_id}_{i}"] = (_tokens[start:end], _mask[start:end])
                    # Prepare the additional token for easier slicing later. Only non-last chunk has next_token.
                    next_token = None if (i == num_chunks - 1 and last_chunk_size == 0) else _tokens[end]
                    self.buffer.put(f"{self.global_doc_id}_{i}", self.seq_len, next_token)
                if last_chunk_size != 0:
                    self.docs[f"{self.global_doc_id}_{num_chunks}"] = (_tokens[num_chunks * self.seq_len:], _mask[num_chunks * self.seq_len:])
                    self.buffer.put(f"{self.global_doc_id}_{num_chunks}", last_chunk_size, None)
            else:
                # Add to the dictionary, not directly into self.tokens like in SequenceIterator.
                self.docs[str(self.global_doc_id)] = (_tokens, _mask)
                # Add to buffer to help packing the currrent document.
                self.buffer.put(str(self.global_doc_id), doc_len, None)

            self.global_doc_id += 1

            if self.buffer.is_ready():
                padding_token_counts = [0] * self.buffer_size
                truncation_bools = [False] * self.buffer_size
                # Extend each bin (full length sequence) to self.tokens
                packed_bins = self.buffer.get_packed_bins().items()
                for bin_id, doc_tups in packed_bins:
                    # Concat the list of docs and we will have a packed sequence.
                    packed_tokens = []
                    packed_masks = []
                    for doc_id, doc_len, next_token in doc_tups:
                        doc_tokens, doc_masks = self.docs[doc_id]
                        self.docs.pop(doc_id)
                        packed_tokens.extend(doc_tokens)
                        packed_masks.extend(doc_masks)

                    # If the next_token of the last doc exists, there's a truncation.
                    truncation_bools[bin_id] = next_token is not None

                    # For seqs that are not full, need to add paddings.
                    if len(packed_tokens) < self.seq_len:
                        padding_token_counts[bin_id] = self.seq_len - len(packed_tokens)
                        packed_tokens.extend([IGNORE_INDEX] * padding_token_counts[bin_id])
                        packed_masks.extend([True] * padding_token_counts[bin_id])  # We use -100 as padding tokens so no need to do maksing

                    # Prepare an extra token for slicing of label tokens.
                    if truncation_bools[bin_id]:
                        packed_tokens.append(next_token)
                        packed_masks.append(True)
                    else:
                        packed_tokens.append(IGNORE_INDEX)
                        packed_masks.append(True)

                    self.tokens.extend(packed_tokens)
                    self.mask.extend(packed_masks)
                
                # Now, self.tokens should have exact size of n_buffer_toks because self.buffer handles it.
                buffer_total_tok_count = self.buffer_size * (self.seq_len + 1)
                assert len(self.tokens) == len(self.mask) == buffer_total_tok_count

                x_tokens = np.array(self.tokens[:buffer_total_tok_count]).reshape(self.buffer_size, self.seq_len + 1)[:,:-1]
                x_tokens[x_tokens == IGNORE_INDEX] = 0  # Make sure token ids in x_tokens are valid non-neg int.
                y_tokens = np.array(self.tokens[:buffer_total_tok_count]).reshape(self.buffer_size, self.seq_len + 1)[:,1:]
                y_mask = np.array(self.mask[:buffer_total_tok_count]).reshape(self.buffer_size, self.seq_len + 1)[:,1:]
                padding_token_counts_np = np.array(padding_token_counts)
                truncation_bools_np = np.array(truncation_bools)

                self.tokens = self.tokens[buffer_total_tok_count:]
                self.mask = self.mask[buffer_total_tok_count:]
                assert len(self.tokens) == len(self.mask) == 0

                seq_tokens: List[List[int]] = x_tokens.tolist()
                tgt_tokens: List[List[int]] = y_tokens.tolist()
                tgt_mask: List[List[bool]] = y_mask.tolist()

                assert len(seq_tokens) == len(tgt_tokens) == len(tgt_mask) == self.buffer_size

                if len(seq_tokens) > 0:
                    do_persist_state = True

                # Permutate and yield.
                for idx in self.rng.permutation(len(seq_tokens)):
                    assert len(seq_tokens[idx]) == len(tgt_tokens[idx]) == self.seq_len
                    self.current_jsonl_sample_processed_sequences_count += 1
                    yield seq_tokens[idx], tgt_tokens[idx], tgt_mask[idx], padding_token_counts_np[idx], truncation_bools_np[idx]

            # We are done processing all sequences from this JSONL sample.
            # Persist the state of the JSONL iterator, so that we can resume from this sample again.
            if do_persist_state:
                self._persist_sample_state()
                do_persist_state = False


    def set_state(
        self,
        state: Dict[str, Any],
    ):
        self.iterator.set_position(state["position"])
        self.rng.set_state(deserialize_rng_state(state["rng_state"]))
        self.tokens = state["tokens"]
        self.mask = state["mask"]
        self.global_doc_id = state["global_doc_id"]

        # Restore buffer and docs state
        if "buffer_state" in state:
            self.buffer.set_state(state["buffer_state"])
        if "docs" in state:
            self.docs = copy(state["docs"])
        
        self._persist_sample_state()

        # Fast forward the iterator to skip already processed sequences.
        for _ in range(state["current_jsonl_sample_processed_sequences_count"]):
            next(self.iter)

    def get_state(self):
        return {
            "position": self.current_iterator_position,
            "rng_state": self.current_sample_rng,
            "current_jsonl_sample_processed_sequences_count": self.current_jsonl_sample_processed_sequences_count,
            "tokens": self.current_tokens,
            "mask": self.current_mask,
            "global_doc_id": self.current_global_doc_id,
            "buffer_state": self.current_buffer_state,
            "docs": self.current_docs,
        }


class SFTSequenceIterator:
    """
    SFT version of SequenceIterator that handles multiturn conversations.
    This implements a naive way of packing -- keep packing more documents until it's longer than seq_len.
    Wraps a JSONLIterator and returns an iterator over token sequences for SFT.
    To enable reloading, we do the following steps -
    1. Keep track of the current sample of the wrapped JSONLIterator.
    2. Keep track of how many sequences we have consumed so far from this Sequence Iterator.
    During reloading -
    1. If we have picked up all sequences from the SequenceIterator, we just iterate over the next sample from JSONLIterator
        (i.e. just reload the state and proceed as usual).
    2. If we haven't picked up all sequences from the SequenceIterator, we set the JSONLIterator state to the sample we were processing.
        And then fast forward the Iterator to ignore already processed sequences.
    """

    def __init__(
        self,
        iterator: JSONLIterator,
        content_key: str,
        tokenizer: Tokenizer,
        seq_len: int,
        buffer_size: int,
        rng: np.random.RandomState,
    ):
        self.tokenizer = tokenizer
        self.iterator = iterator
        self.content_key = content_key
        self.iter = iter(self.gen())
        self.x_tokens: List[int] = []
        self.y_tokens: List[int] = []
        self.buffer_size = buffer_size
        self.seq_len = seq_len
        self.n_buffer_toks = buffer_size * seq_len
        self.rng = rng
        self._persist_sample_state()

    def _persist_sample_state(self):
        self.current_jsonl_sample_processed_sequences_count = 0
        self.current_iterator_position = self.iterator.get_position()
        self.current_sample_rng = serialize_rng_state(self.rng)
        self.current_x_tokens = copy(self.x_tokens)
        self.current_y_tokens = copy(self.y_tokens)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self):
        do_persist_state = False
        # The underlying iterator has infinite set to True so no need to handle tail buffer block.
        for sample in self.iterator:
            assert len(self.x_tokens) <= self.n_buffer_toks
            multiturn_tokens = tokenize_multiturn(
                sample, self.tokenizer, self.content_key
            )
            new_x_tokens = multiturn_tokens["input_ids"]
            new_y_tokens = multiturn_tokens["labels"]

            if len(new_x_tokens) == 0:
                continue

            if len(self.x_tokens) % self.seq_len == 0:
                pass  # No need to pad if there are exactly multiple sequences
            elif len(new_x_tokens) > self.seq_len:
                # Always pad if the new sample is already longer than the seq_len
                cur_seq_len = len(self.x_tokens) % self.seq_len
                # e.g. [1,2],[1,2,3,4,5],[1,2] -> [1,2,0,0],[1,2,3,4],[5,1,2], two paddings, one truncation
                # Pad the current incomplete seq to the full seq_len
                self.x_tokens.extend([self.tokenizer.pad_id] * (self.seq_len - cur_seq_len))
                self.y_tokens.extend([self.tokenizer.pad_id] * (self.seq_len - cur_seq_len))
            else:
                # Fill in each sequence as much as possible. Pad to seq_len if current incomplete seq doesn't fit.
                cur_seq_len = len(self.x_tokens) % self.seq_len
                if cur_seq_len + len(new_x_tokens) > self.seq_len:
                    # e.g. [1,2],[1,2,3],[1,2] -> [1,2,0,0],[1,2,3,0],[1,2], three paddings, no truncation
                    # Pad the current incomplete seq to the full seq_len
                    self.x_tokens.extend([self.tokenizer.pad_id] * (self.seq_len - cur_seq_len))
                    self.y_tokens.extend([self.tokenizer.pad_id] * (self.seq_len - cur_seq_len))

            # Fill new seq into the current seq because there is still room
            self.x_tokens.extend(new_x_tokens)
            self.y_tokens.extend(new_y_tokens)

            while len(self.x_tokens) > self.n_buffer_toks:
                x = np.array(self.x_tokens[:self.n_buffer_toks]).reshape(1, -1)
                y = np.array(self.y_tokens[1:self.n_buffer_toks + 1]).reshape(1, -1)
                self.x_tokens = self.x_tokens[self.n_buffer_toks:]
                self.y_tokens = self.y_tokens[self.n_buffer_toks:]
                assert x.shape == y.shape == (1, self.buffer_size * self.seq_len)

                seq_tokens: List[List[int]] = []
                tgt_tokens: List[List[int]] = []
                tgt_mask: List[List[int]] = []
                for i in range(self.buffer_size):
                    a, b = i * self.seq_len, (i + 1) * self.seq_len
                    seq_tokens.append(x[0, a:b].tolist())
                    tgt_tokens.append(y[0, a:b].tolist())
                    tgt_mask.append([True] * self.seq_len)

                if len(seq_tokens) > 0:
                    do_persist_state = True

                for idx in self.rng.permutation(len(seq_tokens)):
                    assert len(seq_tokens[idx]) == len(tgt_tokens[idx]) == self.seq_len
                    self.current_jsonl_sample_processed_sequences_count += 1
                    yield seq_tokens[idx], tgt_tokens[idx], tgt_mask[idx]

            # We are done processing all sequences from this JSONL sample.
            # Persist the state of the JSONL iterator, so that we can resume from this sample again.
            if do_persist_state:
                self._persist_sample_state()
                do_persist_state = False

    def set_state(
        self,
        state: Dict[str, Any],
    ):
        self.iterator.set_position(state["position"])
        self.rng.set_state(deserialize_rng_state(state["rng_state"]))
        self.x_tokens = state["x_tokens"]
        self.y_tokens = state["y_tokens"]
        self._persist_sample_state()

        # Fast forward the iterator to skip already processed sequences.
        for _ in range(state["current_jsonl_sample_processed_sequences_count"]):
            next(self.iter)

    def get_state(self):
        return {
            "position": self.current_iterator_position,
            "rng_state": self.current_sample_rng,
            "current_jsonl_sample_processed_sequences_count": self.current_jsonl_sample_processed_sequences_count,
            "x_tokens": self.current_x_tokens,
            "y_tokens": self.current_y_tokens,
        }


class SFTPackingSequenceIterator:
    """
    SFT version of BestFitPackingSequenceIterator that handles multiturn conversations.
    This implements best fit packing.
    Wraps a JSONLIterator and returns an iterator over token sequences for SFT.
    To enable reloading, we do the following steps -
    1. Keep track of the current sample of the wrapped JSONLIterator.
    2. Keep track of how many sequences we have consumed so far from this Sequence Iterator.
    During reloading -
    1. If we have picked up all sequences from the SequenceIterator, we just iterate over the next sample from JSONLIterator
        (i.e. just reload the state and proceed as usual).
    2. If we haven't picked up all sequences from the SequenceIterator, we set the JSONLIterator state to the sample we were processing.
        And then fast forward the Iterator to ignore already processed sequences.
    """

    def __init__(
        self,
        iterator: JSONLIterator,
        content_key: str,
        tokenizer: Tokenizer,
        seq_len: int,
        buffer_size: int,
        rng: np.random.RandomState,
        src_name: str,
    ):
        self.tokenizer = tokenizer
        self.iterator = iterator
        self.content_key = content_key
        self.iter = iter(self.gen())
        self.x_tokens: List[int] = []
        self.y_tokens: List[int] = []
        self.buffer_size = buffer_size
        self.seq_len = seq_len
        self.n_buffer_toks = buffer_size * seq_len
        self.rng = rng
        self.src_name = src_name

        self.global_doc_id = 0
        self.buffer = BestFitBuffer(buffer_size, seq_len)
        # Key value pair is <doc_id:str, (x_tokens, y_tokens)>
        self.docs = {}
        self._persist_sample_state()

    def _persist_sample_state(self):
        self.current_jsonl_sample_processed_sequences_count = 0
        self.current_iterator_position = self.iterator.get_position()
        self.current_sample_rng = serialize_rng_state(self.rng)
        self.current_x_tokens = copy(self.x_tokens)
        self.current_y_tokens = copy(self.y_tokens)
        self.current_global_doc_id = self.global_doc_id
        # Persist buffer and docs for correct state restoration
        self.current_buffer_state = self.buffer.get_state()
        self.current_docs = copy(self.docs)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iter)

    def gen(self):
        do_persist_state = False
        # The underlying iterator has infinite set to True so no need to handle tail buffer block.
        for sample in self.iterator:
            assert len(self.x_tokens) <= self.n_buffer_toks

            _multiturn_tokens = tokenize_multiturn(
                sample, self.tokenizer, self.content_key
            )
            _new_x_tokens = _multiturn_tokens["input_ids"]
            _new_y_tokens = _multiturn_tokens["labels"]
            doc_len = len(_new_x_tokens)

            if doc_len > self.seq_len:
                # if the doc is too long, need to chunk it first.
                num_chunks = doc_len // self.seq_len
                last_chunk_size = doc_len % self.seq_len
                for i in range(num_chunks):
                    start = i * self.seq_len
                    end = (i+1) * self.seq_len
                    self.docs[f"{self.global_doc_id}_{i}"] = (_new_x_tokens[start:end], _new_y_tokens[start:end])
                    # Prepare the additional token for easier slicing later. Only non-last chunk has next_token.
                    next_token = None if (i == num_chunks - 1 and last_chunk_size == 0) else _new_x_tokens[end]
                    self.buffer.put(f"{self.global_doc_id}_{i}", self.seq_len, next_token)
                if last_chunk_size != 0:
                    self.docs[f"{self.global_doc_id}_{num_chunks}"] = (_new_x_tokens[num_chunks * self.seq_len:], _new_y_tokens[num_chunks * self.seq_len:])
                    self.buffer.put(f"{self.global_doc_id}_{num_chunks}", last_chunk_size, None)
            else:
                # Add to the dictionary, not directly into self.x_tokens like in SequenceIterator.
                self.docs[str(self.global_doc_id)] = (_new_x_tokens, _new_y_tokens)
                # Add to buffer to help packing the currrent document.
                self.buffer.put(str(self.global_doc_id), doc_len)

            self.global_doc_id += 1

            if self.buffer.is_ready():
                padding_token_counts = [0] * self.buffer_size
                truncation_bools = [False] * self.buffer_size
                # Extend each bin (full length sequence) to self.x_tokens
                packed_bins = self.buffer.get_packed_bins().items()
                for bin_id, doc_tups in packed_bins:
                    # Concat the list of docs and we will have a packed sequence.
                    packed_x_tokens = []
                    packed_y_tokens = []
                    for doc_id, doc_len in doc_tups:
                        doc_x_tokens, doc_y_tokens = self.docs[doc_id]
                        self.docs.pop(doc_id)
                        packed_x_tokens.extend(doc_x_tokens)
                        packed_y_tokens.extend(doc_y_tokens)
                
                    # If the next_token of the last doc exists, there's a truncation.
                    truncation_bools[bin_id] = next_token is not None

                    # For seqs that are not full, need to add paddings.
                    if len(packed_x_tokens) < self.seq_len:
                        padding_token_counts[bin_id] = self.seq_len - len(packed_x_tokens)
                        # For seqs that are not full, need to add paddings.
                        # We use -100 as padding tokens so no need to do maksing
                        packed_x_tokens.extend([IGNORE_INDEX] * padding_token_counts[bin_id])
                        packed_y_tokens.extend([IGNORE_INDEX] * padding_token_counts[bin_id])
                    
                    # Prepare an extra token for slicing of label tokens.
                    if truncation_bools[bin_id]:
                        packed_x_tokens.append(next_token)
                        packed_y_tokens.append(next_token)
                    else:
                        packed_x_tokens.append(IGNORE_INDEX)
                        packed_y_tokens.append(IGNORE_INDEX)

                    self.x_tokens.extend(packed_x_tokens)
                    self.y_tokens.extend(packed_y_tokens)

                # Now, self.tokens should have exact size of n_buffer_toks because self.buffer handles it.
                buffer_total_tok_count = self.buffer_size * (self.seq_len + 1)
                assert len(self.x_tokens) == len(self.y_tokens) == buffer_total_tok_count

                x_tokens = np.array(self.x_tokens[:buffer_total_tok_count]).reshape(self.buffer_size, self.seq_len + 1)[:,:-1]
                x_tokens[x_tokens == IGNORE_INDEX] = 0  # Make sure token ids in x_tokens are valid non-neg int.
                y_tokens = np.array(self.y_tokens[:buffer_total_tok_count]).reshape(self.buffer_size, self.seq_len + 1)[:,1:]
                padding_token_counts_np = np.array(padding_token_counts)
                truncation_bools_np = np.array(truncation_bools)

                self.tokens = self.tokens[buffer_total_tok_count:]
                assert len(self.tokens) == 0

                seq_tokens: List[List[int]] = x_tokens.tolist()
                tgt_tokens: List[List[int]] = y_tokens.tolist()

                assert len(seq_tokens) == len(tgt_tokens) == self.buffer_size

                if len(seq_tokens) > 0:
                    do_persist_state = True

                # Permutate and yield.
                for idx in self.rng.permutation(len(seq_tokens)):
                    assert len(seq_tokens[idx]) == len(tgt_tokens[idx]) == self.seq_len
                    self.current_jsonl_sample_processed_sequences_count += 1
                    # TODO: Mask should reflect IGNORE_INDEX tokens too.
                    tgt_mask = [True] * self.seq_len
                    yield seq_tokens[idx], tgt_tokens[idx], tgt_mask[idx], padding_token_counts_np[idx], truncation_bools_np[idx]

            # We are done processing all sequences from this JSONL sample.
            # Persist the state of the JSONL iterator, so that we can resume from this sample again.
            if do_persist_state:
                self._persist_sample_state()
                do_persist_state = False

    def set_state(
        self,
        state: Dict[str, Any],
    ):
        self.iterator.set_position(state["position"])
        self.rng.set_state(deserialize_rng_state(state["rng_state"]))
        self.x_tokens = state["x_tokens"]
        self.y_tokens = state["y_tokens"]
        self.global_doc_id = state["global_doc_id"]

        # Restore buffer and docs state
        if "buffer_state" in state:
            self.buffer.set_state(state["buffer_state"])
        if "docs" in state:
            self.docs = copy(state["docs"])

        self._persist_sample_state()

        # Fast forward the iterator to skip already processed sequences.
        for _ in range(state["current_jsonl_sample_processed_sequences_count"]):
            next(self.iter)

    def get_state(self):
        return {
            "position": self.current_iterator_position,
            "rng_state": self.current_sample_rng,
            "current_jsonl_sample_processed_sequences_count": self.current_jsonl_sample_processed_sequences_count,
            "x_tokens": self.current_x_tokens,
            "y_tokens": self.current_y_tokens,
            "global_doc_id": self.current_global_doc_id,
            "buffer_state": self.current_buffer_state,
            "docs": self.current_docs,
        }