from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Optional
from functools import partial
from logging import getLogger
from pathlib import Path
import os
import re
import numpy as np

from xllm.data.collection import AvailableDataset
from xllm.data.index import build_chunk_index, reload_chunk_index, verify_index


logger = getLogger()


class JSONLChunksDataset:
    def __init__(
        self, name: str, data_dir: str, pattern: str, n_files: int, content_key: str
    ):
        # dataset info
        self.name = name
        self.data_dir = data_dir
        self.pattern = pattern
        self.n_files = n_files
        self.content_key = content_key

        # update data path
        assert os.path.isdir(self.data_dir), self.data_dir

        # retrieve chunks / verify they are all there
        self.chunk_paths: List[Path] = self.retrieve_chunk_paths()
        if len(self.chunk_paths) != self.n_files:
            raise RuntimeError(
                f"Unexpected number of chunks. "
                f"Found {len(self.chunk_paths)}, expected {self.n_files}."
            )

        self._chunk_indexes: Optional[List[np.ndarray]] = None

    def retrieve_chunk_paths(self) -> List[Path]:
        logger.info(f"Searching for chunks in {self.data_dir} ...")
        paths: List[Path] = []
        n_files = 0
        for root_dir, _, fnames in os.walk(self.data_dir):
            for fname in fnames:
                n_files += 1
                if not fname.endswith(".jsonl"):
                    continue
                if re.match(self.pattern, fname):
                    paths.append(Path(root_dir) / fname)
        logger.info(
            f"Found {len(paths)} files in {self.data_dir} "
            f'that matched the pattern "{self.pattern}" ({n_files} in total)'
        )
        return sorted(paths)

    def build_chunk_indexes(self, num_processes: int, overwrite: bool):
        """
        Build chunk indexes.
        """
        logger.info(f"Building indexes (num_processes={num_processes}) ...")
        assert num_processes >= 1
        f = partial(
            build_chunk_index, content_key=self.content_key, overwrite=overwrite
        )
        if num_processes == 1:
            for path in self.chunk_paths:
                f(path=path)
        else:
            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                for i, _ in enumerate(executor.map(f, self.chunk_paths, chunksize=1)):
                    logger.info(f"{i + 1} / {len(self.chunk_paths)}")

    def verify_chunk_indexes(self, num_processes: int):
        """
        Verify chunk indexes.
        """
        logger.info(f"Verifying indexes (num_processes={num_processes}) ...")
        assert num_processes >= 1
        f = partial(verify_index, content_key=self.content_key)
        if num_processes == 1:
            for path in self.chunk_paths:
                f(path=path)
        else:
            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                for i, _ in enumerate(executor.map(f, self.chunk_paths, chunksize=1)):
                    logger.info(f"{i + 1} / {len(self.chunk_paths)}")

    def reload_chunk_indexes(self):
        assert self._chunk_indexes is None
        logger.info(f"Reloading {len(self.chunk_paths)} chunk indexes ...")
        self._chunk_indexes = [reload_chunk_index(path) for path in self.chunk_paths]
        logger.info(f"Reloaded {len(self.chunk_paths)} chunk indexes.")

    @property
    def chunk_indexes(self) -> List[np.ndarray]:
        assert self._chunk_indexes is not None
        return self._chunk_indexes

    def print_summary(self) -> Dict[str, int]:
        GB = 1024**3
        n_files = 0
        n_lines = 0
        n_chars = 0

        def pad(s: str) -> str:
            return s + (" " * (max(len(str(p)) for p in self.chunk_paths) - len(s)))

        # print by decreasing size
        path_with_indexes = list(zip(self.chunk_paths, self.chunk_indexes))
        path_with_indexes = sorted(path_with_indexes, key=lambda x: x[1][0, -1])[::-1]

        for path, index in path_with_indexes:
            assert index.ndim == 2 and index.shape[0] == 3, index.shape
            n_files += 1
            n_lines += index.shape[1]
            n_chars += int(index[2, -1])
            logger.info(
                f"{pad(str(path))} -- n lines: {index.shape[1]:>8} -- "
                f"n chars: {int(index[2, -1]):>13} ({int(index[2, -1])/GB:.3f} GB)"
            )
        assert len(self.chunk_paths) == n_files
        logger.info(
            f"Total: {n_files} files -- {n_lines} lines -- {n_chars} chars "
            f"({n_chars/GB:.3f} GB)"
        )
        return {"n_files": n_files, "n_lines": n_lines, "n_chars": n_chars}

    @staticmethod
    def from_dict(name: str, dataset: AvailableDataset) -> "JSONLChunksDataset":
        return JSONLChunksDataset(
            name=name,
            data_dir=dataset.data_dir,
            content_key=dataset.content_key,
            n_files=dataset.n_files,
            pattern=dataset.pattern,
        )
