import numpy as np
from collections import defaultdict, deque
from typing import cast, Optional, Tuple, Union, Iterator, List, Set, Any, Dict
from copy import deepcopy
from tqdm import tqdm
class Packer:
    def __init__(self, seq_len: int, pad_id: int):
        self.seq_len = seq_len
        self.pad_id = pad_id

    def pack(self, documents: List[List[int]]) -> List[List[int]]:
        raise NotImplementedError

class BestFitPacker:
    def __init__(self, seq_len: int, max_active_bins: int = 1024, pad_id: int = -1):
        self.seq_len = seq_len
        self.max_active_bins = max_active_bins
        self.pad_id = pad_id

        self.pending_chunks: List[Tuple[List[int], int, int, str, int, bool]] = []
        
        self.bins = defaultdict(list)
        self.bin_lengths = defaultdict(int)
        
        self._reset_tree_structures()

    def _reset_tree_structures(self):
        self.next_bin_id = 0
        self.tree = [0] * (self.seq_len * 2)
        self.tree[0] = None 
        self.space2bin = defaultdict(deque)

    def _tree_update(self, k, target):
        if k < 1 or k > self.seq_len: return 
        leaf_idx = len(self.tree) // 2 - 1 + k
        if self.tree[leaf_idx] == target: return
        self.tree[leaf_idx] = target
        i = leaf_idx // 2
        while i > 0:
            left, right = i * 2, i * 2 + 1
            self.tree[i] = max(self.tree[left], self.tree[right])
            i //= 2

    def _find_best_fit_bin(self, doc_len):
        if doc_len > self.seq_len: return None, None
        if self.tree[1] >= doc_len:
            i = 1
            while i < len(self.tree) // 2:
                left, right = i * 2, i * 2 + 1
                if self.tree[left] >= doc_len: i = left
                else: i = right
            rem = self.tree[i]
            bin_id = self.space2bin[rem].popleft()
            if not self.space2bin[rem]:
                self.space2bin.pop(rem)
                self._tree_update(rem, 0)
            return bin_id, rem
        elif self.next_bin_id < self.max_active_bins:
            bin_id = self.next_bin_id
            self.next_bin_id += 1
            return bin_id, self.seq_len
        return None, None

    def add_docs(self, docs: List[Dict]):
        for item in docs:
            tokens = item['tokens']
            src_id = item.get('src_id', -1)
            line_idx = item.get('line_idx', -1)
            filename = item.get('filename', "unknown") 
            
            n = len(tokens)
            if n == 0: continue
            
            is_long_doc = (n > self.seq_len)
            
            if is_long_doc:
                for i in range(0, n, self.seq_len):
                    chunk = tokens[i : i + self.seq_len]
                    chunk_is_truncated = (i == 0)
                    
                    self.pending_chunks.append((
                        chunk, 
                        len(chunk), 
                        src_id, 
                        filename, 
                        line_idx, 
                        chunk_is_truncated  
                    ))
            else:
                self.pending_chunks.append((
                    tokens, 
                    n, 
                    src_id, 
                    filename, 
                    line_idx, 
                    False  
                ))

    def process_packing(self):
        if not self.pending_chunks: return
        self.pending_chunks.sort(key=lambda x: x[1], reverse=True)
        
        unpacked = []

        for tokens, length, src_id, filename, line_idx, is_truncated in self.pending_chunks:
            bin_id, old_space = self._find_best_fit_bin(length)
            
            if bin_id is not None:
                self.bins[bin_id].append((tokens, src_id, filename, line_idx, is_truncated))
                self.bin_lengths[bin_id] += length
                new_space = old_space - length
                if new_space > 0:
                    self.space2bin[new_space].append(bin_id)
                    self._tree_update(new_space, new_space)
            else:
                unpacked.append((tokens, length, src_id, filename, line_idx, is_truncated))
        self.pending_chunks = unpacked

    def get_batches(self, force_flush: bool = False, min_fill_ratio: float = 0.99) -> List[Tuple]:
        if not self.bins: return []
        
        results = []
        recycled_chunks = []
        
        for bin_id, chunks in self.bins.items():
            current_len = self.bin_lengths[bin_id]
            fill_ratio = current_len / self.seq_len

            is_qualified = (fill_ratio >= min_fill_ratio) or force_flush

            if is_qualified:
                full_seq = []
                src_ids = []
                filenames = [] 
                line_idxs = []
                has_truncation = False
                
                for tokens, s_id, fname, l_idx, is_trunc in chunks:
                    full_seq.extend(tokens)
                    src_ids.append(s_id)
                    filenames.append(fname) 
                    line_idxs.append(l_idx)
                    
                    if is_trunc:
                        has_truncation = True
                
                current_len = len(full_seq)
                padding_count = 0
                
                if current_len < self.seq_len:
                    padding_count = self.seq_len - current_len
                    full_seq.extend([self.pad_id] * padding_count)
                
                truncation_flag = 1 if has_truncation else 0
                
                results.append((full_seq, src_ids, filenames, line_idxs, padding_count, truncation_flag))
            else:

                for chunk_data in chunks:
                    tokens = chunk_data[0]
                    s_id = chunk_data[1]
                    fname = chunk_data[2]
                    l_idx = chunk_data[3]
                    is_trunc = chunk_data[4]
                    length = len(tokens)
                    recycled_chunks.append([tokens, length, s_id, fname, l_idx, is_trunc])

        self.bins.clear()
        self.bin_lengths.clear()
        self._reset_tree_structures()
        
        if recycled_chunks:
            self.pending_chunks.extend(recycled_chunks)
            
        return results

    def get_state(self) -> Dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "next_bin_id": self.next_bin_id,
            "pending_chunks": deepcopy(self.pending_chunks),
            "bins": {k: list(v) for k, v in self.bins.items()},
        }

    def set_state(self, state: Dict[str, Any]):
        self.seq_len = state["seq_len"]
        self.next_bin_id = state["next_bin_id"]
        self.pending_chunks = state["pending_chunks"]
        
        self.bins = defaultdict(list)
        for k, v in state["bins"].items():
            key = int(k) if isinstance(k, str) and k.isdigit() else k
            self.bins[key] = v

        self._rebuild_tree()

    def _rebuild_tree(self):
        self.bin_lengths = defaultdict(int)
        self._reset_tree_structures()

        for bin_id, chunks in self.bins.items():
            current_len = 0
            for chunk_data in chunks:
                current_len += len(chunk_data[0])
            
            self.bin_lengths[bin_id] = current_len

            remaining_space = self.seq_len - current_len
            if remaining_space > 0:
                self.space2bin[remaining_space].append(bin_id)
                self._tree_update(remaining_space, remaining_space)

class NaivePacker:
    def __init__(self, seq_len: int, pad_id: int = 0):
        self.seq_len = seq_len
        self.pad_id = pad_id
        # Tuple: (tokens, length, src_id, filename, line_idx, is_truncated)
        self.pending_chunks: deque = deque()
        
        self.bins = defaultdict(list)
        self.bin_lengths = defaultdict(int)
        
        self.next_bin_id = 0

    def add_docs(self, docs: List[Dict]):
        for item in docs:
            tokens = item['tokens']
            src_id = item.get('src_id', -1)
            line_idx = item.get('line_idx', -1)
            filename = item.get('filename', "unknown") 
            
            n = len(tokens)
            if n == 0: continue
            
            is_truncated = (n > self.seq_len)
            
            if is_truncated:
                for i in range(0, n, self.seq_len):
                    chunk = tokens[i : i + self.seq_len]
                    self.pending_chunks.append((chunk, len(chunk), src_id, filename, line_idx, is_truncated))
            else:
                self.pending_chunks.append((tokens, n, src_id, filename, line_idx, is_truncated))

    def process_packing(self):
        if not self.pending_chunks: return

        current_bin_id = self.next_bin_id
        
        if not self.bins and current_bin_id == 0:
            pass 
        elif self.bins:
            current_bin_id = max(0, self.next_bin_id - 1)

        while self.pending_chunks:
            tokens, length, src_id, filename, line_idx, is_truncated = self.pending_chunks.popleft()
            
            current_len = self.bin_lengths[current_bin_id]
            
            if current_len + length <= self.seq_len:
                self.bins[current_bin_id].append((tokens, src_id, filename, line_idx, is_truncated))
                self.bin_lengths[current_bin_id] += length
            else:
                if self.bin_lengths[current_bin_id] > 0:
                    self.next_bin_id = current_bin_id + 1
                    current_bin_id = self.next_bin_id
                
                self.bins[current_bin_id].append((tokens, src_id, filename, line_idx, is_truncated))
                self.bin_lengths[current_bin_id] = length
                
        self.next_bin_id = current_bin_id + 1

    def get_batches(self) -> List[Tuple[List[int], List[int], List[str], List[int], int, int]]:
        if not self.bins: return []
        
        results = []
        sorted_bin_ids = sorted(self.bins.keys())
        
        for bin_id in sorted_bin_ids:
            chunks = self.bins[bin_id]
            full_seq = []
            src_ids = []
            filenames = [] 
            line_idxs = []
            
            has_truncation = False
            
            for tokens, s_id, fname, l_idx, is_trunc in chunks:
                full_seq.extend(tokens)
                src_ids.append(s_id)
                filenames.append(fname) 
                line_idxs.append(l_idx)
                
                if is_trunc:
                    has_truncation = True
            
            current_len = len(full_seq)
            padding_count = 0
            
            if current_len < self.seq_len:
                padding_count = self.seq_len - current_len
                full_seq.extend([self.pad_id] * padding_count)
            
            truncation_flag = 1 if has_truncation else 0
            
            results.append((full_seq, src_ids, filenames, line_idxs, padding_count, truncation_flag))
            
        self.bins.clear()
        self.bin_lengths.clear()
        self.next_bin_id = 0 
        
        return results

    def get_state(self) -> Dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "next_bin_id": self.next_bin_id,
            "pending_chunks": list(self.pending_chunks),
            "bins": {k: list(v) for k, v in self.bins.items()},
            "bin_lengths": dict(self.bin_lengths),
        }

    def set_state(self, state: Dict[str, Any]):
        self.next_bin_id = state["next_bin_id"]
        self.pending_chunks = deque(state["pending_chunks"])
        self.bin_lengths = defaultdict(int, state["bin_lengths"])
        
        self.bins = defaultdict(list)
        for k, v in state["bins"].items():
            self.bins[int(k) if isinstance(k, str) and k.isdigit() else k] = v