"""Small helpers shared by the MoVA and BBQ training loops."""

import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger()


def count_real_tokens(x: np.ndarray, pad_id: Optional[int] = None) -> int:
    """Number of non-pad input tokens in a host-side batch.

    Iterators pad ``x`` with -1 (Arrow, the packers' default); when the
    tokenizer has a non-negative pad id, that id is excluded too. Counting on
    the numpy batch avoids a device sync.
    """
    real = x >= 0
    if pad_id is not None and pad_id >= 0:
        real &= x != pad_id
    return int(np.count_nonzero(real))


class NonFiniteGradGuard:
    """Skip optimizer steps whose (global) grad norm is NaN/inf.

    The grad norm is reduced over every rank before this check, so all ranks
    take the same decision. ``max_consecutive`` consecutive non-finite steps
    raise ``FloatingPointError`` so a diverged run stops instead of looping.
    """

    def __init__(self, max_consecutive: int) -> None:
        if max_consecutive < 1:
            raise ValueError(
                f"max_consecutive must be >= 1, got {max_consecutive}"
            )
        self.max_consecutive = int(max_consecutive)
        self.consecutive = 0
        self.total = 0

    def should_skip(self, grad_norm: float, step: int) -> bool:
        """Return True if this step must be skipped. ``step`` is the step being attempted."""
        if math.isfinite(grad_norm):
            self.consecutive = 0
            return False
        self.consecutive += 1
        self.total += 1
        if self.consecutive >= self.max_consecutive:
            raise FloatingPointError(
                f"Non-finite grad norm ({grad_norm}) for {self.consecutive} "
                f"consecutive steps at step {step} (limit "
                f"max_consecutive_nonfinite_steps={self.max_consecutive}); aborting "
                "before a poisoned update or checkpoint."
            )
        logger.warning(
            "Non-finite grad norm (%s) at step %d: skipping the optimizer step "
            "and dropping the gradients (%d consecutive, %d total, abort at %d).",
            grad_norm, step, self.consecutive, self.total, self.max_consecutive,
        )
        return True
