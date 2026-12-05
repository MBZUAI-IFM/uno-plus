"""Shared ownership and cleanup of resources created by training runs."""

from dataclasses import dataclass
from logging import getLogger
import os
import signal
from pathlib import Path
from typing import List, Optional, Tuple

import torch


logger = getLogger()


def ensure_no_checkpoint_artifacts(dump_dir: Path) -> None:
    checkpoint_dir = dump_dir / "checkpoints"
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise RuntimeError(
            f"resume_from_checkpoint=false but checkpoints exist in {checkpoint_dir}"
        )


@dataclass
class CleanupResult:
    errors: List[Tuple[str, BaseException]]
    failed_on_any_rank: bool

    def as_error(self) -> Optional[RuntimeError]:
        if self.errors:
            names = ", ".join(name for name, _ in self.errors)
            return RuntimeError(f"Training resource cleanup failed: {names}")
        if self.failed_on_any_rank:
            return RuntimeError("Training resource cleanup failed on another rank")
        return None


class RunResources:
    """Own resources whose cleanup must run on success and failure paths."""

    def __init__(self) -> None:
        self.data_iterator = None
        self.checkpointer = None
        self.mloggers = {}
        self.wandb_run = None
        self.previous_term_handler = None
        self._close_result: Optional[CleanupResult] = None

    def start_logging(self, cfg) -> None:
        self.previous_term_handler = signal.getsignal(signal.SIGTERM)

        def terminate(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminate)
        if cfg.slurm.is_master and cfg.log_wandb:
            try:
                import wandb
            except ImportError as error:
                raise RuntimeError("W&B logging requested but wandb is unavailable") from error
            self.wandb_run = wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                name=cfg.wandb_name or Path(cfg.dump_dir).name,
                id=os.environ.get("WANDB_RUN_ID") or None,
                resume=os.environ.get("WANDB_RESUME") or None,
                config=cfg.to_dict(),
            )

    def close(self, exit_code: int) -> CleanupResult:
        if self._close_result is not None:
            return self._close_result

        errors = []
        actions = []
        if self.data_iterator is not None:
            actions.append(("data iterator", self.data_iterator.close))
        if self.checkpointer is not None:
            actions.append(("checkpointer", self.checkpointer.close))
        actions.extend(
            (f"metric logger {name}", metric_logger.close)
            for name, metric_logger in self.mloggers.items()
        )
        for name, action in actions:
            try:
                logger.info("Closing %s...", name)
                action()
                logger.info("Closed %s.", name)
            except BaseException as error:
                logger.exception("Failed to close %s", name)
                errors.append((name, error))

        failed_on_any_rank = bool(errors)
        if exit_code == 0 and torch.distributed.is_initialized():
            try:
                failed = torch.tensor(
                    int(bool(errors)), device=torch.cuda.current_device(), dtype=torch.int32
                )
                torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
                failed_on_any_rank = bool(failed.item())
            except BaseException as error:
                logger.exception("Failed to aggregate cleanup errors")
                errors.append(("cleanup aggregation", error))
                failed_on_any_rank = True

        if torch.distributed.is_initialized():
            try:
                logger.info("Destroying torch distributed process group...")
                torch.distributed.destroy_process_group()
                logger.info("Destroyed torch distributed process group.")
            except BaseException as error:
                logger.exception("Failed to destroy process group")
                errors.append(("process group", error))

        if self.wandb_run is not None:
            try:
                self.wandb_run.finish(
                    exit_code=int(exit_code != 0 or failed_on_any_rank or bool(errors))
                )
            except BaseException as error:
                logger.exception("Failed to close W&B run")
                errors.append(("W&B", error))

        if self.previous_term_handler is not None:
            signal.signal(signal.SIGTERM, self.previous_term_handler)
            self.previous_term_handler = None

        self._close_result = CleanupResult(
            errors, failed_on_any_rank or bool(errors)
        )
        return self._close_result
