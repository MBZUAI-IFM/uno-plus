import math
import os

from xllm.config import TrainerConf
from xllm.data.iterator.base import DataIterator
from xllm.data.iterator.single_jsonl import SingleJSONLIterator
from xllm.data.iterator.multi_jsonl import MultiJSONLIterator
from xllm.data.tokenizer import Tokenizer

from xllm.data.iterator.jsonl import JSONLIterator, RawSequenceIterator
from xllm.data.iterator.multi_jsonl import GlobalMixingIterator
from xllm.data.iterator.packer import BestFitPacker, NaivePacker
from xllm.data.iterator.arrow_iterator import ArrowIterator
from xllm.data.iterator.rollout_jsonl_iterator import RolloutJSONLIterator, MultiRolloutJSONLIterator

from typing import cast, Optional, Tuple, Union, Iterator, List, Set, Any, Dict

def build_training_iterator(tokenizer: Tokenizer, cfg: TrainerConf) -> DataIterator:
    if cfg.iter_type == "single_jsonl":
        return SingleJSONLIterator(
            tokenizer=tokenizer,
            data=cfg.data,
            seq_len=cfg.seq_len,
            batch_size=cfg.batch_size,
            buffer_size=cfg.iter_jsonl.buffer_size,
            content_key=cfg.content_key,
            world_rank=cfg.data_parallel_rank,
            world_size=cfg.data_parallel_size,
            infinite=True,
        )
    elif cfg.iter_type == "multi":
        data_items = _parse_data_config(cfg.data)
        raw_iterators = []
        weights = []

        for path, weight in data_items:
            jsonl_it = JSONLIterator(
                fpath=path,
                world_rank=cfg.data_parallel_rank,
                world_size=cfg.data_parallel_size,
                infinite=True
            )
            raw_it = RawSequenceIterator(
                jsonl_iterator=jsonl_it,
                tokenizer=tokenizer,
                content_key=cfg.content_key,
            )
            raw_iterators.append(raw_it)
            weights.append(weight)

        pad_id = tokenizer.pad_id
        if pad_id is None: pad_id = -1
        packing_type = getattr(cfg.iter_multi, "packing_type", "best_fit").lower()
        
        if packing_type == "best_fit":
            packer = BestFitPacker(
                seq_len=cfg.seq_len + 1, 
                max_active_bins=int(cfg.iter_multi.buffer_size * 1.02), 
                pad_id=pad_id
            )
            if cfg.data_parallel_rank == 0:
                print(f"[Data] Using BestFitPacker with buffer_size={cfg.iter_multi.buffer_size}")

        elif packing_type == "normal":
            packer = NaivePacker(
                seq_len=cfg.seq_len + 1, 
                pad_id=pad_id
            )
            if cfg.data_parallel_rank == 0:
                print(f"[Data] Using NaivePacker (First-Fit FIFO)")

        else:
            raise ValueError(f"Unknown packing_type: {packing_type}. Supported: 'best_fit', 'normal'")

        return GlobalMixingIterator(
            tokenizer=tokenizer,
            iterators=raw_iterators,
            weights=weights,
            packer=packer,
            batch_size=cfg.batch_size,
            global_buffer_size=cfg.iter_multi.buffer_size,
            world_rank=cfg.data_parallel_rank,
            enable_logging=cfg.iter_multi.debug_data_source, 
            log_dir=os.path.join(cfg.dump_dir, "data_debug_logs")
        )    
    elif cfg.iter_type == "arrow":
        assert cfg.iter_arrow.data_dir, "iter_arrow.data_dir must be set when iter_type='arrow'"
        pad_id = (tokenizer.pad_id if tokenizer is not None and tokenizer.pad_id is not None else 0)
        return ArrowIterator(
            data_dir=cfg.iter_arrow.data_dir,
            batch_size=cfg.batch_size,
            target_seq_len=cfg.seq_len,
            pad_id=pad_id,
            world_rank=cfg.data_parallel_rank,
            world_size=cfg.data_parallel_size,
            infinite=True,
            shuffle_shards=cfg.iter_arrow.shuffle_shards,
            shuffle_seed=cfg.iter_arrow.shuffle_seed,
        )
    elif cfg.iter_type == "rollout_jsonl":
        assert cfg.iter_rollout_jsonl.data_file, "iter_rollout_jsonl.data_file must be set"
        assert tokenizer is not None, "tokenizer required for rollout_jsonl iterator"
        from xllm.data.tokenizer.huggingface import HuggingFaceTokenizer
        assert isinstance(tokenizer, HuggingFaceTokenizer), \
            "rollout_jsonl requires tokenizer.type='huggingface'"
        pad_id = tokenizer.pad_id if tokenizer.pad_id >= 0 else tokenizer.eos_id
        return RolloutJSONLIterator(
            hf_tokenizer=tokenizer._tokenizer,
            data_file=cfg.iter_rollout_jsonl.data_file,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            pad_id=pad_id,
            world_rank=cfg.data_parallel_rank,
            world_size=cfg.data_parallel_size,
            infinite=True,
            shuffle=cfg.iter_rollout_jsonl.shuffle,
            shuffle_seed=cfg.iter_rollout_jsonl.shuffle_seed,
        )
    elif cfg.iter_type == "multi_rollout_jsonl":
        assert cfg.iter_multi_rollout_jsonl.data, \
            "iter_multi_rollout_jsonl.data must be set (e.g. 'math.jsonl:1.0,logic.jsonl:1.0')"
        assert tokenizer is not None, "tokenizer required for multi_rollout_jsonl iterator"
        from xllm.data.tokenizer.huggingface import HuggingFaceTokenizer
        assert isinstance(tokenizer, HuggingFaceTokenizer), \
            "multi_rollout_jsonl requires tokenizer.type='huggingface'"
        pad_id = tokenizer.pad_id if tokenizer.pad_id >= 0 else tokenizer.eos_id
        return MultiRolloutJSONLIterator(
            hf_tokenizer=tokenizer._tokenizer,
            data=cfg.iter_multi_rollout_jsonl.data,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            pad_id=pad_id,
            world_rank=cfg.data_parallel_rank,
            world_size=cfg.data_parallel_size,
            infinite=True,
            shuffle=cfg.iter_multi_rollout_jsonl.shuffle,
            shuffle_seed=cfg.iter_multi_rollout_jsonl.shuffle_seed,
        )
    else:
        raise RuntimeError(f"Unknown iterator type: {cfg.iter_type}")

def _parse_data_config(data_config: str) -> List[Tuple[str, float]]:
    items = []
    for part in data_config.split(','):
        if ':' in part:
            path, weight = part.split(':')
            weight = float(weight)
        else:
            path = part
            weight = 1.0 
        items.append((path, weight))
    return items