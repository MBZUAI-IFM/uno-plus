import abc
import os
import re
import shutil
from asyncio import FIRST_EXCEPTION
from concurrent import futures
from concurrent.futures import Future
from logging import getLogger
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pathlib import Path
import torch
import torch.distributed.checkpoint as dist_ckpt
from torch.distributed import ProcessGroup

from xllm.config import Config
from xllm.distributed import (
    get_model_parallel_rank,
    get_hybrid_shard_data_parallel_group,
)
from xllm.utils import (
    wait_for_folder_to_exists,
    wait_for_all_files_to_be_in_dir,
    get_master_rank_in_replicated_group,
)

PREFIX = "checkpoint_"
CHECKPOINT_FOLDER_NAME = "checkpoints"
regex = re.compile(rf"{PREFIX}(?P<step>\d+)")
regex_for_tmp = re.compile(rf"tmp.{PREFIX}(?P<step>\d+)")

logger = getLogger()


LOG_INTERVAL = 60

# Written by rank 0 once every rank has finished writing a checkpoint. Its
# presence is what marks a checkpoint directory as complete.
CHECKPOINT_MARKER = "config.json"

ASYNC_CHECKPOINTING_UNSUPPORTED = (
    "async_checkpointing=true is not crash-safe and is disabled: AsyncCheckpointer "
    "writes the completion marker (config.json) and prunes older checkpoints while "
    "the DCP writes are still in flight, so a crash can leave a 'complete' checkpoint "
    "with missing shards after the last good one was deleted. It also ignores "
    "dcp_for_optimizer=false. Use async_checkpointing=false."
)


def write_checkpoint_marker(checkpoint_dir: Path, content: str) -> Path:
    """Atomically write the completion marker into ``checkpoint_dir``.

    The content goes to a temporary file in the same directory, is fsynced and
    then renamed over the marker, so readers either see no marker or the full
    file, never a truncated one. The directory is fsynced so the rename itself
    survives a node crash.
    """
    checkpoint_dir = Path(checkpoint_dir)
    marker = checkpoint_dir / CHECKPOINT_MARKER
    tmp = checkpoint_dir / f".{CHECKPOINT_MARKER}.tmp.{os.getpid()}"
    try:
        with tmp.open("w") as fp:
            fp.write(content)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, marker)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:
        dir_fd = os.open(checkpoint_dir, os.O_RDONLY)
    except OSError:
        return marker
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
    return marker


def is_complete_checkpoint(checkpoint_dir: Path) -> bool:
    return (Path(checkpoint_dir) / CHECKPOINT_MARKER).is_file()


class Checkpointer(abc.ABC):
    @abc.abstractmethod
    def save_latest_checkpoint(
        self,
        model_state: Dict[str, Any],
        optimizer_state: Dict[str, Any],
        training_state: Dict[str, Any],
        step: int,
    ):
        pass

    @abc.abstractmethod
    def wait_for_all(self):
        pass

    @abc.abstractmethod
    def check_ok(self):
        pass

    @abc.abstractmethod
    def close(self):
        pass


class SyncCheckpointer(Checkpointer):
    def __init__(
        self,
        dump_dir: str,
        cfg: Config,
        global_rank: int,
        world_size: int,
        keep_last: int = -1,
        keep_checkpoint_every_step: Union[int, Sequence[int]] = -1,
    ):
        self.dump_dir = dump_dir
        self.cfg = cfg
        self.global_rank = global_rank
        self.world_size = world_size
        self.keep_last = keep_last
        self.keep_checkpoint_every_step = keep_checkpoint_every_step
        self.hsdp_group = get_hybrid_shard_data_parallel_group()

    def save_latest_checkpoint(
        self,
        model_state: Dict[str, Any],
        optimizer_state: Dict[str, Any],
        training_state: Dict[str, Any],
        step: int,
    ):
        save_latest_checkpoint(
            model_state=model_state,
            optimizer_state=optimizer_state,
            training_state=training_state,
            dump_dir=self.dump_dir,
            global_rank=self.global_rank,
            world_size=self.world_size,
            step=step,
            hsdp_group = self.hsdp_group,
            keep_last=self.keep_last,
            keep_checkpoint_every_step=self.keep_checkpoint_every_step,
            cfg=self.cfg,
            torch_barrier=True,
        )

    def check_ok(self):
        pass

    def wait_for_all(self):
        return

    def close(self):
        pass


class AsyncCheckpointer(Checkpointer):
    def __init__(
        self,
        dump_dir: str,
        cfg: Config,
        global_rank: int,
        world_size: int,
        keep_last: int = -1,
        keep_checkpoint_every_step: Union[int, Sequence[int]] = -1,
        timeout: int = 1800,
    ):
        self.model_future: Optional[Future] = None
        self.optim_future: Optional[Future] = None
        self.timeout = timeout
        self.dump_dir = dump_dir
        self.cfg = cfg
        self.global_rank = global_rank
        self.world_size = world_size
        self.keep_last = keep_last
        self.keep_checkpoint_every_step = keep_checkpoint_every_step
        self.hsdp_group = get_hybrid_shard_data_parallel_group()

    def save_latest_checkpoint(
        self,
        model_state: Dict[str, Any],
        optimizer_state: Dict[str, Any],
        training_state: Dict[str, Any],
        step: int,
    ):
        logger.info(f"Starting: launch async checkpointing step {step}")

        # we wait for all previous checkpointing to be finished
        self.wait_for_all()

        model_future, optim_future = save_latest_checkpoint(
            model_state=model_state,
            optimizer_state=optimizer_state,
            training_state=training_state,
            dump_dir=self.dump_dir,
            global_rank=self.global_rank,
            world_size=self.world_size,
            step=step,
            hsdp_group=self.hsdp_group,
            keep_last=self.keep_last,
            keep_checkpoint_every_step=self.keep_checkpoint_every_step,
            cfg=self.cfg,
            torch_barrier=False,
        )
        self.model_future = model_future
        self.optim_future = optim_future
        logger.info(f"Done: launch async checkpointing step {step}")

    def wait_for_all(self):
        if self.model_future is None and self.optim_future is None:
            return
        logger.info(
            f"AsyncCheckpointer: going to wait for previous checkpointing to finish"
        )
        done, not_done = futures.wait(
            [self.model_future, self.optim_future], timeout=self.timeout, return_when=FIRST_EXCEPTION
        )
        if len(not_done) > 0:
            raise RuntimeError(f"Still checkpointing after timeout {self.timeout}s!")
        assert len(done) == 2
        _ = self.model_future.result()  # raise
        _ = self.optim_future.result()  # raise
        self.model_future = None
        self.optim_future = None
        logger.info(f"AsyncCheckpointer: done waiting for previous checkpointing")

    def check_ok(self):
        if self.model_future is not None and self.model_future.done():
            _ = self.model_future.result()  # raise
            self.model_future = None
        if self.optim_future is not None and self.optim_future.done():
            _ = self.optim_future.result()
            self.optim_future = None

    def close(self):
        self.wait_for_all()


def save_latest_checkpoint(
    model_state: Dict[str, Any],
    optimizer_state: Dict[str, Any],
    training_state: Dict[str, Any],
    dump_dir: str,
    global_rank: int,
    world_size: int,
    step: int,
    hsdp_group: ProcessGroup,
    cfg: Config,
    keep_last: int = -1,
    keep_checkpoint_every_step: Union[int, Sequence[int]] = -1,
    torch_barrier: bool = True,
    sleep_interval: float = float(os.environ.get("XLLM_CKPT_POLL_S", "10")),
    timeout_folder_exists: float = 300,  # 5min
    timeout_all_shard_exists: float = 300,  # 5min
) -> Optional[Tuple[Future, Future]]:
    """
    keep_last:
        keep the `keep_last` checkpoint_path
        if -1, keep all checkpoints
    keep_checkpoint_modulo_step:
        keep all past checkpoints whose step is a multiple of keep_checkpoint_every_step
        (an int, or a sequence of periods)
        if -1, it will only use the keep_last argument

    We save checkpoint in folder dump_dir / "checkpoints" / f"checkpoint_{step}"
    To reload a checkpoint, we are supposed to find the latest one with `get_latest_checkpoint`.

    A checkpoint dir "checkpoint_{step}" is complete only once rank 0 has atomically written its
     config.json marker, after every rank finished dumping. Dirs without the marker are ignored by
     pruning and treated as broken on resume.

    For ablations training, we delete old checkpoints to keep space (using keep_last = 1 for instance).
    But for the large scale run or when we will have async eval, we probably want to keep all checkpoints, or at
    least all the one useful for eval.
    """

    assert keep_last >= 1 or keep_last == -1
    assert world_size > global_rank >= 0

    model_future = optim_future = None
    tp_rank = get_model_parallel_rank()

    dump_dir_ = Path(dump_dir)
    checkpoint_dir = get_checkpoint_dir(dump_dir_, step)
    model_path = checkpoint_dir / sharded_model_dir(tp_rank)
    optim_path = checkpoint_dir / sharded_optim_dir(tp_rank)
    training_checkpoint_dir = checkpoint_dir / training_state_dir()

    logger.info("Waiting for all gpus to begin checkpointing...")

    if global_rank == 0:
        if checkpoint_dir.exists():
            raise RuntimeError(
                f"Checkpoint {checkpoint_dir} already exists, this should not happen!"
            )
        checkpoint_dir.mkdir(exist_ok=False, parents=True)
        training_checkpoint_dir.mkdir(exist_ok=False, parents=False)
        logger.info(f"Created {checkpoint_dir}")

    wait_for_folder_to_exists(
        [training_checkpoint_dir],
        log_interval=LOG_INTERVAL,
        sleep_interval=sleep_interval,
        timeout=timeout_folder_exists,
    )

    save_optimizer = optimizer_state is not None

    if save_optimizer:
        if torch.distributed.get_rank(hsdp_group) == 0:
            optim_path.mkdir(exist_ok=False, parents=False)

        wait_for_folder_to_exists(
            [optim_path],
            log_interval=LOG_INTERVAL,
            sleep_interval=sleep_interval,
            timeout=timeout_folder_exists,
        )

    if torch_barrier:
        torch.distributed.barrier()
        logger.info("All gpus ready for checkpointing.")

    assert checkpoint_dir.exists(), f"Should not happens {checkpoint_dir}"
    logger.info(f"checkpoint dir exists: {checkpoint_dir}")
    logger.info(f"Checkpointing (step {step}) in {checkpoint_dir} ...")

    if torch_barrier:
        dist_ckpt.save(model_state, checkpoint_id=model_path, process_group=hsdp_group)
        if save_optimizer:
            if cfg.dcp_for_optimizer:
                dist_ckpt.save(optimizer_state, checkpoint_id=optim_path, process_group=hsdp_group)
            else:
                master_rank = get_master_rank_in_replicated_group(global_rank, cfg.fully_sharded_size)
                optim_path = optim_path / sharded_optim_name(master_rank)
                if global_rank == master_rank:
                    torch.save(optimizer_state, optim_path)
        else:
            logger.info("Skipping optimizer state save (save_optimizer_state=False).")
    else:
        model_future = dist_ckpt.async_save(model_state, checkpoint_id=model_path, process_group=hsdp_group)
        if save_optimizer:
            optim_future = dist_ckpt.async_save(optimizer_state, checkpoint_id=optim_path, process_group=hsdp_group)
        else:
            logger.info("Skipping optimizer state save (save_optimizer_state=False).")

    training_state_path = training_checkpoint_dir / training_state_name(global_rank)
    torch.save(training_state, training_state_path)
    logger.info("Checkpoint done.")

    if torch_barrier:
        logger.info("Waiting for all gpus to finish checkpointing...")
        # allows to remove the burden on NFS
        torch.distributed.barrier()
        logger.info("Checkpointing done for all gpus.")

    if global_rank == 0:
        all_training_states: List[Tuple[int, Path]] = []
        for this_rank in range(world_size):
            all_training_states.append((this_rank, training_checkpoint_dir / training_state_name(rank=this_rank)))

        wait_for_all_files_to_be_in_dir(
            root_dir=training_checkpoint_dir,
            filename_to_rank={p.name: r for r, p in all_training_states},
            log_interval=LOG_INTERVAL,
            sleep_interval=sleep_interval,
            timeout=timeout_all_shard_exists,
        )

        # dumping config for async eval; also the checkpoint's completion marker
        write_checkpoint_marker(checkpoint_dir, cfg.to_json())

        logger.info(f"Final checkpointing dir is done: {checkpoint_dir}")

    # everything below is to symlink the latest checkpoint
    # and remove the old ones (master process only)
    if global_rank != 0:
        return model_future, optim_future

    # we keep all checkpoints, do not remove anything
    if keep_last == -1:
        return model_future, optim_future

    to_delete = checkpoints_to_prune(
        dump_dir_ / CHECKPOINT_FOLDER_NAME,
        current_checkpoint=checkpoint_dir,
        keep_last=keep_last,
        keep_checkpoint_every_step=keep_checkpoint_every_step,
    )
    logger.info(
        f"Going to delete {len(to_delete)} past checkpoints with steps: "
        f"{[ckpt_path_to_step(p) for p in to_delete]}"
    )
    for to_delete_checkpoint_path in to_delete:
        logger.info(f"Deleting: {to_delete_checkpoint_path} ...")
        shutil.rmtree(to_delete_checkpoint_path)
        logger.info("Deleted.")
    logger.info(f"Deleted {len(to_delete)} past checkpoints.")

    return model_future, optim_future


def checkpoint_keep_periods(cfg) -> List[int]:
    """Step periods whose checkpoints are never pruned: eval checkpoints (when
    ``keep_eval_checkpoints``) and ``keep_checkpoint_every``."""
    periods = []
    if getattr(cfg, "keep_eval_checkpoints", False) and cfg.eval_freq > 0:
        periods.append(cfg.eval_freq)
    if getattr(cfg, "keep_checkpoint_every", -1) > 0:
        periods.append(cfg.keep_checkpoint_every)
    return periods


def checkpoints_to_prune(
    ckpt_folder: Path,
    current_checkpoint: Path,
    keep_last: int,
    keep_checkpoint_every_step: Union[int, Sequence[int]] = -1,
) -> List[Path]:
    """Complete checkpoints that fall outside the retention policy.

    Only directories carrying the completion marker are candidates: an
    unmarked directory may still be being written (or is a crash leftover
    that startup cleanup handles), and deleting by position among unmarked
    dirs could remove the last durable checkpoint. The ``keep_last`` newest
    complete checkpoints are kept, plus every step multiple of
    ``keep_checkpoint_every_step``, plus ``current_checkpoint`` itself even if
    stale higher-step directories exist.
    """
    assert keep_last >= 1
    complete = _get_sorted_checkpoints(ckpt_folder, complete_only=True)
    current_checkpoint = Path(current_checkpoint)
    stale = [
        p for p in _get_sorted_checkpoints(ckpt_folder)
        if ckpt_path_to_step(p) > ckpt_path_to_step(current_checkpoint)
    ]
    if stale:
        logger.warning(
            f"Found checkpoint dirs with a higher step than the current {current_checkpoint}: "
            f"{[p.name for p in stale]}; they are left untouched."
        )
    periods = (
        [keep_checkpoint_every_step]
        if isinstance(keep_checkpoint_every_step, int)
        else list(keep_checkpoint_every_step)
    )
    periodic = {
        p for p in complete
        for period in periods
        if period > 0 and ckpt_path_to_step(p) % period == 0
    }
    # XLLM_KEEP_LAST_EXCLUDES_PERIODIC=1: the keep_last newest checkpoints are counted among the
    # non-periodic ones only, so a permanently kept multiple of keep_checkpoint_every_step does
    # not take one of the rolling slots. Unset/0 keeps the original policy.
    if os.environ.get("XLLM_KEEP_LAST_EXCLUDES_PERIODIC", "0") == "1":
        rolling = [p for p in complete if p not in periodic]
        to_keep = set(rolling[-keep_last:])
    else:
        to_keep = set(complete[-keep_last:])
    to_keep.add(current_checkpoint)
    to_keep.update(periodic)
    return [c for c in complete if c not in to_keep]


def get_latest_checkpoint_paths_for_sharded_states(
    dump_dir: str,
    global_rank: int,
    fully_sharded_size: Optional[int],
    dcp_for_optimizer: bool,
    allow_missing_optimizer: bool = False,
    world_size: Optional[int] = None,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    latest_checkpoint = get_latest_checkpoint_path(dump_dir, global_rank, strict=True)
    if latest_checkpoint is None:
        return None, None, None

    latest_checkpoint_dir = Path(latest_checkpoint)
    if global_rank == 0:
        quarantine_incomplete_checkpoints_after(latest_checkpoint_dir)
    tp_rank = get_model_parallel_rank()
    model_path = latest_checkpoint_dir / sharded_model_dir(tp_rank)
    optim_path = latest_checkpoint_dir / sharded_optim_dir(tp_rank)
    training_state_path = resolve_training_state_path(
        latest_checkpoint_dir, global_rank, world_size
    )

    assert model_path.exists(), f"Checkpoint for model shard doesn't exists: {model_path}"
    if not optim_path.exists():
        if allow_missing_optimizer:
            optim_path = None
        else:
            raise AssertionError(
                f"Checkpoint for optim shard doesn't exists: {optim_path}"
            )
    assert training_state_path.exists(), f"Checkpoint for training state doesn't exists: {training_state_path}"
    if optim_path is not None and not dcp_for_optimizer:
        master_rank = get_master_rank_in_replicated_group(global_rank, fully_sharded_size)
        optim_path = optim_path / sharded_optim_name(master_rank)

    return model_path, optim_path, training_state_path


def count_training_state_files(checkpoint_dir: Path) -> int:
    return len(list((Path(checkpoint_dir) / training_state_dir()).glob("training_state.*.pth")))


def resolve_training_state_path(
    checkpoint_dir: Path, global_rank: int, world_size: Optional[int] = None
) -> Path:
    """Pick the training-state file this rank should load.

    Training state is written once per global rank. When the checkpoint was
    written at the same world size, each rank reads its own file. Otherwise
    the per-rank files do not line up with the current ranks, so every rank
    reads rank 0's file: it is always present, and for the MoVA Arrow
    iterator its data cursor is the shared global frontier. Whether that
    position is usable at the new topology is decided by the caller (the data
    iterator must support a resharded resume).
    """
    state_dir = Path(checkpoint_dir) / training_state_dir()
    own_path = state_dir / training_state_name(global_rank)
    n_files = count_training_state_files(checkpoint_dir)
    same_topology = world_size is None or n_files == world_size
    if own_path.exists() and same_topology:
        return own_path
    fallback_path = state_dir / training_state_name(0)
    logger.warning(
        f"Checkpoint {checkpoint_dir} has {n_files} training-state files "
        f"(current world size: {world_size}); rank {global_rank} loads the shared "
        f"fields from {fallback_path} instead of {own_path}."
    )
    return fallback_path


def expected_torch_save_optimizer_names(
    fully_sharded_size: int,
    replicated_size: int,
    model_parallel_size: int,
    model_parallel_rank: int,
) -> List[str]:
    """File names a per-rank torch.save optimizer dir holds for one TP rank.

    Mirrors get_master_rank_in_replicated_group: the master of each replicated
    group is ``shard * replicated_size * model_parallel_size + tp_rank``.
    """
    return sorted(
        sharded_optim_name(shard * replicated_size * model_parallel_size + model_parallel_rank)
        for shard in range(fully_sharded_size)
    )


def torch_save_optimizer_layout_mismatch(
    optim_dir: Path,
    fully_sharded_size: int,
    replicated_size: int,
    model_parallel_size: int,
    model_parallel_rank: int,
) -> Optional[str]:
    """Describe why a torch.save optimizer dir cannot be loaded here, or None.

    Each optim<master>.pt holds the local FSDP flat-parameter slice of one
    shard, named by the global rank of its replicated group's master. If the
    shard count or the replica count changed, the name this rank computes
    either does not exist or belongs to a different shard, so loading it
    would silently restore the wrong optimizer slice.
    """
    saved = sorted(p.name for p in Path(optim_dir).glob("optim*.pt"))
    expected = expected_torch_save_optimizer_names(
        fully_sharded_size, replicated_size, model_parallel_size, model_parallel_rank
    )
    if saved == expected:
        return None
    return (
        f"optimizer dir {optim_dir} holds {len(saved)} per-rank torch.save shards "
        f"{saved[:4]}{'...' if len(saved) > 4 else ''} but the current topology "
        f"(fully_sharded_size={fully_sharded_size}, replicated_size={replicated_size}, "
        f"model_parallel_size={model_parallel_size}) expects {len(expected)} shards "
        f"{expected[:4]}{'...' if len(expected) > 4 else ''}"
    )


def get_base_model_checkpoint_path(
    base_model_dir: str, global_rank: int, fully_sharded_size: Optional[int], dcp_for_optimizer: bool
) -> Tuple[Path, Optional[Path]]:
    tp_rank = get_model_parallel_rank()
    model_path = Path(base_model_dir) / sharded_model_dir(tp_rank)
    if not model_path.exists():
        logger.info("Sharded base model doesn't exists, loading from full checkpoint state...")
        model_path = Path(base_model_dir) / full_model_dir(tp_rank)
    assert model_path.exists(), f"Checkpoint for based model doesn't exists: {model_path}"

    optim_path = Path(base_model_dir) / sharded_optim_dir(tp_rank)
    if not optim_path.exists():
        optim_path = None
    elif not dcp_for_optimizer:
        master_rank = get_master_rank_in_replicated_group(global_rank, fully_sharded_size)
        optim_path = optim_path / sharded_optim_name(master_rank)

    return model_path, optim_path


def _warn_incomplete_checkpoints(skipped: List[Path], latest: Optional[Path]) -> None:
    if not skipped:
        return
    target = f"the newest complete checkpoint {latest}" if latest is not None else "nothing"
    logger.warning(
        "!" * 80 + "\n"
        f"!!! Ignoring {len(skipped)} checkpoint dir(s) without the completion marker "
        f"{CHECKPOINT_MARKER} (half-written dump, e.g. a crash during save): "
        f"{[p.name for p in skipped]}. Resuming from {target}. "
        "Nothing is deleted.\n" + "!" * 80
    )


def get_latest_checkpoint_path(dump_dir: str, global_rank: int, strict: bool) -> Optional[str]:
    """Return the newest complete checkpoint dir in ``dump_dir``, or None.

    Dirs without the completion marker are skipped (loudly) and never deleted.
    With ``strict``, finding only incomplete dirs is an error rather than a
    fresh start.
    """
    dump_dir_ = Path(dump_dir)
    checkpoint_folder = dump_dir_ / CHECKPOINT_FOLDER_NAME
    if not checkpoint_folder.exists():
        logger.info(f"Checkpoint folder {checkpoint_folder} doesn't exists!")
        return None
    sorted_checkpoints = _get_sorted_checkpoints(checkpoint_folder)
    skipped: List[Path] = []
    for checkpoint_dir in reversed(sorted_checkpoints):
        if is_complete_checkpoint(checkpoint_dir):
            _warn_incomplete_checkpoints(skipped, checkpoint_dir)
            return str(checkpoint_dir)
        skipped.append(checkpoint_dir)
    _warn_incomplete_checkpoints(skipped, None)
    if strict and skipped:
        raise RuntimeError(
            f"No complete checkpoint in {checkpoint_folder}; only dirs without "
            f"{CHECKPOINT_MARKER}: {[p.name for p in skipped]}"
        )
    logger.info(f"No checkpoints in {checkpoint_folder}")
    return None


def quarantine_incomplete_checkpoints_after(latest_checkpoint: Path) -> List[Path]:
    """Rename incomplete dirs newer than ``latest_checkpoint`` out of the way.

    Training resumed from ``latest_checkpoint`` would dump again at their step
    and fail on the existing dir, so they are renamed (never deleted) to
    ``<name>.incomplete-<job>``, which the checkpoint scans ignore. Call on
    global rank 0 only, after resolving the checkpoint to load.
    """
    latest_checkpoint = Path(latest_checkpoint)
    latest_step = ckpt_path_to_step(latest_checkpoint)
    moved = []
    for checkpoint_dir in _get_sorted_checkpoints(latest_checkpoint.parent):
        if ckpt_path_to_step(checkpoint_dir) <= latest_step or is_complete_checkpoint(checkpoint_dir):
            continue
        base = f"{checkpoint_dir.name}.incomplete-{_make_unique('resume')}"
        target = checkpoint_dir.with_name(base)
        suffix = 0
        while target.exists():
            suffix += 1
            target = checkpoint_dir.with_name(f"{base}-{suffix}")
        checkpoint_dir.rename(target)
        logger.warning(
            f"Renamed incomplete checkpoint {checkpoint_dir} -> {target} "
            "(kept for inspection; delete it manually when no longer needed)."
        )
        moved.append(target)
    return moved


def get_checkpoint_dir(dump_dir_: Path, step: int) -> Path:
    return dump_dir_ / CHECKPOINT_FOLDER_NAME / f"{PREFIX}{step:07d}"


def ckpt_path_to_step(p: Path, is_tmp: bool = False) -> int:
    if is_tmp:
        m = regex_for_tmp.match(p.name)
    else:
        m = regex.match(p.name)
    assert m is not None, p.name
    return int(m.group("step"))


def _get_sorted_checkpoints(ckpt_folder: Path, complete_only: bool = False) -> List[Path]:
    """Checkpoint dirs sorted by step; names that do not parse are ignored."""
    candidates = [
        p for p in Path(ckpt_folder).glob(f"{PREFIX}*")
        if p.is_dir() and regex.fullmatch(p.name)
    ]
    if complete_only:
        candidates = [p for p in candidates if is_complete_checkpoint(p)]
    return sorted(candidates, key=ckpt_path_to_step)


def sharded_model_dir(rank: int) -> str:
    return f"sharded_model.tp{rank:02d}"


def full_model_dir(rank: int) -> str:
    return f"full_model.tp{rank:02d}"


def sharded_optim_dir(rank: int) -> str:
    return f"optimizer.tp{rank:02d}"


def sharded_optim_name(rank: int) -> str:
    return f"optim{rank:05d}.pt"


def training_state_dir() -> str:
    return f"training_state"


def training_state_name(rank: int) -> str:
    return f"training_state.{rank:05d}.pth"


def get_last_restart_step(dump_dir: str, global_rank: int) -> int:
    last_ckpt = get_latest_checkpoint_path(dump_dir, global_rank, strict=False)
    if last_ckpt is None:
        return 0
    return ckpt_path_to_step(Path(last_ckpt))


def _make_unique(name: str):
    # should make it more unique to avoid collisions on lock name
    job_id = os.environ.get("SLURM_JOB_ID", 0)
    restart = os.environ.get("SLURM_RESTART_COUNT", 0)
    return f"{name}_{job_id}_{restart}"


def make_checkpointer(
    async_checkpointing: bool,
    dump_dir: str,
    cfg: Config,
    global_rank: int,
    world_size: int,
    keep_last: int = -1,
    keep_checkpoint_every_step: Union[int, Sequence[int]] = -1,
) -> Checkpointer:
    if async_checkpointing:
        raise ValueError(ASYNC_CHECKPOINTING_UNSUPPORTED)
    return SyncCheckpointer(
        dump_dir=dump_dir,
        global_rank=global_rank,
        world_size=world_size,
        keep_last=keep_last,
        keep_checkpoint_every_step=keep_checkpoint_every_step,
        cfg=cfg,
    )
