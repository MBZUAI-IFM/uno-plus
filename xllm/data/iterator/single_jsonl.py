import os
from logging import getLogger
from typing import Optional, Tuple, List, Dict, Iterator, Union, Any
import numpy as np

from xllm.data.iterator.base import Batch, DataIterator
from xllm.data.iterator.jsonl import (
    batch_iterator,
    JSONLIterator,
    ValidJSONLIterator,
    ShuffledJSONLIterator,
)
from xllm.data.tokenizer import Tokenizer


logger = getLogger()


def _get_data_assignment(
    data: str, world_rank: int, world_size: int
) -> Tuple[str, int, int]:
    """
    `data` can be either of the form:
        - fpath
    or
        - fpath1:3,fpath2:8,fpath3:5
    In the second case, data weights must divide the world size.
    """
    # same file for all workers
    if "," not in data:
        fpath = data
        assert fpath.endswith(".jsonl") and os.path.isfile(fpath), fpath
        return fpath, world_rank, world_size

    # otherwise, assign different datasets to each worker
    assignment: List[str] = []
    data_size: Dict[str, int] = {}
    for x in data.split(","):
        fpath, weight = x.split(":")
        assert fpath.endswith(".jsonl") and os.path.isfile(fpath), fpath
        assert fpath not in data_size, fpath
        assert weight.isdigit() and int(weight) > 0
        assignment += [fpath] * int(weight)
        data_size[fpath] = 0
    assert world_size % len(assignment) == 0
    assignment = assignment * (world_size // len(assignment))
    assert len(assignment) == world_size

    # compute data rank for each worker
    data_rank = []
    for fpath in assignment:
        data_rank.append(data_size[fpath])
        data_size[fpath] += 1

    # current worker data
    rank = world_rank
    dataset = assignment[rank]

    return dataset, data_rank[rank], data_size[dataset]


class SingleJSONLIterator(DataIterator):
    """
    Iterator that sequentially iterate over a single .jsonl file.
    Loop indefinitely over the file if `infinite=True`.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        data: str,
        seq_len: int,
        batch_size: int,
        buffer_size: int,
        world_rank: int,
        world_size: int,
        content_key: str,
        infinite: bool,
        valid: bool = False,
        keep_tail: bool = False,
    ):
        self.tokenizer = tokenizer
        self.data = data
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.content_key = content_key
        self.world_rank = world_rank
        self.world_size = world_size
        self.infinite = infinite
        assert 0 <= world_rank < world_size

        self.valid = valid
        self.keep_tail = keep_tail
        self.data_size = 0

        # data assigned to worker / verify paths
        self.data_assignment = _get_data_assignment(data, world_rank, world_size)
        data_path, data_rank, data_size = self.data_assignment
        logger.info(f"Starting iteration on {data_path} ({data_rank}/{data_size}) ...")

        if valid:
            self.jsonl_iterator = ValidJSONLIterator(
                fpath=data_path,
                world_rank=data_rank,
                world_size=data_size,
                infinite=self.infinite,
            )
        else:
            self.jsonl_iterator = ShuffledJSONLIterator(
                fpath=data_path,
                world_rank=data_rank,
                world_size=data_size,
                infinite=self.infinite,
            )

    def __iter__(self) -> Iterator[Batch]:
        return batch_iterator(
            jsonl_iterator=self.jsonl_iterator,
            content_key=self.content_key,
            tokenizer=self.tokenizer,
            seq_len=self.seq_len,
            batch_size=self.batch_size,
            buffer_size=self.buffer_size,
            keep_tail=self.keep_tail,
        )

    def dummy_batch(self, length: int) -> Batch:
        x = np.full((self.batch_size, length), fill_value=self.tokenizer.bos_id, dtype=np.int64)
        y = np.full((self.batch_size, length), fill_value=self.tokenizer.eos_id, dtype=np.int64)
        return Batch(x=x, y=y)

    def set_position(self, position: Union[List[int], List[Dict[str, Any]], None]):
        if position is None:
            return
        logger.warning(
            f"Setting JSONL position on {self.data_assignment} "
            f"({self.world_rank}/{self.world_size}): {position}"
        )
        assert type(position) is list and len(position) == 1 and type(position[0]) is int, position
        self.jsonl_iterator.set_position(position[0])

    def get_position(self) -> Optional[Union[List[int], List[Dict[str, Any]]]]:
        pos = self.jsonl_iterator.get_position()
        return None if pos is None else [pos]

    def close(self):
        self.jsonl_iterator.close()
