"""Opt-in torch.profiler capture of one whole optimizer step (all microbatches).

MOVA_TORCH_PROFILE_STEP=N       profile the optimizer step that completes step N
MOVA_TORCH_PROFILE_RANKS=0,8    global ranks that capture (default 0)
MOVA_TORCH_PROFILE_DIR=<dir>    output dir (default <dump_dir>/profile)
MOVA_TORCH_PROFILE_TRACE=1      also write a gzipped chrome trace (default 1)
MOVA_PROFILE_SCOPES=1           during the capture only, wrap every module forward in
                                record_function("mova_scope:<Class>") (global module hooks)

Writes <dir>/step<N>_rank<r>.txt (op/kernel table by CUDA time) and
<dir>/step<N>_rank<r>.json.gz. Profiling touches no collective, so ranks that
do not capture are unaffected (beyond waiting on slower peers).
"""
import gzip
import os
import shutil
from pathlib import Path
from timeit import default_timer as timer

import torch

from xllm.launch_opts import PROFILE_SCOPES


class _ModuleScopes:
    """Global forward pre/post hooks that open/close a record_function per module call."""

    def __init__(self):
        self._stack = []
        self._handles = []

    def _pre(self, module, args):
        rf = torch.autograd.profiler.record_function("mova_scope:" + type(module).__name__)
        rf.__enter__()
        self._stack.append((id(module), rf))

    def _post(self, module, args, output):
        # pop up to this module's own scope (skips scopes whose post hook never ran)
        while self._stack:
            mid, rf = self._stack.pop()
            rf.__exit__(None, None, None)
            if mid == id(module):
                break

    def __enter__(self):
        from torch.nn.modules.module import (
            register_module_forward_hook, register_module_forward_pre_hook)
        self._handles = [register_module_forward_pre_hook(self._pre),
                         register_module_forward_hook(self._post)]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        while self._stack:
            self._stack.pop()[1].__exit__(None, None, None)


class StepProfiler:
    def __init__(self, global_rank: int, dump_dir: str, logger=None):
        self.step = int(os.environ.get("MOVA_TORCH_PROFILE_STEP", "0") or 0)
        ranks = os.environ.get("MOVA_TORCH_PROFILE_RANKS", "0")
        self.enabled = self.step > 0 and global_rank in {int(r) for r in ranks.split(",") if r.strip()}
        self.rank = global_rank
        self.out = Path(os.environ.get("MOVA_TORCH_PROFILE_DIR", "") or Path(dump_dir) / "profile")
        self.trace = os.environ.get("MOVA_TORCH_PROFILE_TRACE", "1") == "1"
        self.logger = logger
        self._prof = None
        self._scopes = None
        self._t0 = None

    def at_step_boundary(self, completed_steps: int) -> None:
        """Call at the top of the loop when a new optimizer step begins."""
        if not self.enabled:
            return
        if self._prof is None and completed_steps == self.step - 1:
            torch.cuda.synchronize()
            self._prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            )
            self._prof.__enter__()
            if PROFILE_SCOPES:
                self._scopes = _ModuleScopes().__enter__()
            self._t0 = timer()
        elif self._prof is not None and completed_steps == self.step:
            torch.cuda.synchronize()
            wall = timer() - self._t0
            if self._scopes is not None:
                self._scopes.__exit__(None, None, None)
                self._scopes = None
            self._prof.__exit__(None, None, None)
            self.out.mkdir(parents=True, exist_ok=True)
            stem = self.out / f"step{self.step}_rank{self.rank}"
            table = self._prof.key_averages().table(sort_by="cuda_time_total", row_limit=80)
            stem.with_suffix(".txt").write_text(f"wall_s={wall:.3f}\n{table}\n")
            if self.trace:
                raw = str(stem) + ".json"
                self._prof.export_chrome_trace(raw)
                with open(raw, "rb") as src, gzip.open(raw + ".gz", "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.remove(raw)
            if self.logger is not None:
                self.logger.warning("PROFILE_DONE rank=%d step=%d wall=%.2fs -> %s", self.rank, self.step, wall, stem)
            self._prof = None
            self.enabled = False
