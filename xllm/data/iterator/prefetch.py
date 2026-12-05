"""One-batch-ahead background prefetch with checkpoint-exact positions.

``PrefetchIterator(inner)`` reads batch k+1 from ``inner`` on a single worker
thread while the trainer runs batch k. Arrow reads (shard opens, row decoding)
release the GIL for most of their time, so they overlap the step instead of
sitting on the critical path between microbatches.

Checkpoint semantics are unchanged: ``get_position()`` and
``consumed_tokens`` describe the iterator right after the last batch the
trainer *received*, never the one being prefetched, so a resume replays
exactly the batch that was in flight. Optionally the batch arrays are also
copied into pinned host tensors on the worker thread (``pin_memory``), so the
host-to-device copy can be issued with ``non_blocking=True``.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import torch

from .base import DataIterator


class PrefetchIterator(DataIterator):
    def __init__(self, inner: DataIterator, pin_memory: bool = False):
        self.inner = inner
        self.pin_memory = bool(pin_memory)
        self.supports_resharded_resume = getattr(inner, "supports_resharded_resume", False)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-prefetch")
        self._future = None
        self._position = inner.get_position()
        self._consumed_tokens = getattr(inner, "consumed_tokens", 0)

    def _fetch(self):
        batch = next(self.inner)
        pinned = None
        if self.pin_memory:
            pinned = {}
            for name in ("x", "y", "mask"):
                value = getattr(batch, name, None)
                if isinstance(value, np.ndarray):
                    pinned[name] = torch.from_numpy(value).pin_memory()
        return batch, pinned, self.inner.get_position(), getattr(self.inner, "consumed_tokens", 0)

    def __iter__(self):
        return self

    def __next__(self):
        if self._future is None:
            self._future = self._pool.submit(self._fetch)
        batch, pinned, position, consumed = self._future.result()
        self._future = self._pool.submit(self._fetch)
        self._position, self._consumed_tokens = position, consumed
        self.last_pinned = pinned
        return batch

    @property
    def consumed_tokens(self):
        return self._consumed_tokens

    def get_position(self):
        return self._position

    def _drain(self):
        if self._future is not None:
            try:
                self._future.result()
            except Exception:  # the batch is discarded anyway
                pass
            self._future = None

    def set_position(self, position):
        self._drain()
        self.inner.set_position(position)
        self._position = self.inner.get_position()
        self._consumed_tokens = getattr(self.inner, "consumed_tokens", 0)

    def close(self):
        self._drain()
        self._pool.shutdown(wait=True)
        self.inner.close()


def to_device(batch_array: Optional[np.ndarray], pinned: Optional[torch.Tensor], device="cuda") -> Any:
    """``torch.from_numpy(a).cuda()``, or a non-blocking copy from a pinned tensor."""
    if batch_array is None:
        return None
    if pinned is not None:
        return pinned.to(device, non_blocking=True)
    return torch.from_numpy(batch_array).to(device)
