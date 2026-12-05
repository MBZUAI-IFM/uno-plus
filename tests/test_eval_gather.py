"""CPU/gloo checks for xllm.eval.utils per-rank result gathering.

A failure on the gathering rank must raise on every rank promptly (it used to
leave the other ranks blocked in a barrier until the process-group timeout),
and stale per-rank shards from an earlier run must not leak into a rerun.
"""

import datetime
import json
import os
import tempfile
import time
from pathlib import Path

import torch.distributed as dist
import torch.multiprocessing as mp

import xllm.eval.task.base  # noqa: F401  (import order used by the eval runner)
import xllm.eval.utils as eval_utils

PG_TIMEOUT_S = 60


def _row(value):
    return {"raw": {"input": "dropped"}, "value": value}


def _worker(rank: int, world_size: int, rendezvous: str, dump_dir: str, scenario: str) -> None:
    eval_utils.get_model_parallel_rank = lambda: 0
    eval_utils.get_context_parallel_rank = lambda: 0
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=PG_TIMEOUT_S),
    )
    try:
        shard_dir = Path(dump_dir) / "eval_results" / "task"
        if scenario == "stale":
            if rank == 0:
                # Leftovers of a failed earlier run, including one from a
                # larger world size.
                shard_dir.mkdir(parents=True, exist_ok=True)
                for name in ("0.jsonl", "1.jsonl", "7.jsonl"):
                    (shard_dir / name).write_text(json.dumps(_row("stale")) + "\n")
            dist.barrier()
        eval_utils.reset_cur_data("task", dump_dir, rank)

        if scenario == "missing_shard" and rank != 0:
            pass  # this rank never writes its shard
        else:
            eval_utils.save_cur_data([_row(f"r{rank}")], "task", dump_dir, rank)

        start = time.time()
        if scenario == "missing_shard":
            try:
                eval_utils.gather_and_save_data("task", dump_dir, rank, world_size)
            except RuntimeError as e:
                elapsed = time.time() - start
                assert elapsed < PG_TIMEOUT_S / 2, elapsed
                if rank == 0:
                    assert "Expected" in str(e), e
            else:
                raise AssertionError(f"rank {rank}: gather did not raise")
            return

        eval_utils.gather_and_save_data("task", dump_dir, rank, world_size)
        dist.barrier()
        gathered = Path(dump_dir) / "eval_results" / "task.jsonl"
        rows = [json.loads(line) for line in gathered.read_text().splitlines()]
        assert sorted(r["value"] for r in rows) == [f"r{r}" for r in range(world_size)], rows
        assert all("input" not in r["raw"] for r in rows)
        assert not list(shard_dir.glob("*.jsonl"))
    finally:
        dist.destroy_process_group()


def _run(scenario: str, world_size: int = 3) -> None:
    with tempfile.TemporaryDirectory(prefix="xllm-eval-gather-") as tmp:
        rendezvous = os.path.join(tmp, "rdzv")
        dump_dir = os.path.join(tmp, "dump")
        mp.spawn(
            _worker,
            args=(world_size, rendezvous, dump_dir, scenario),
            nprocs=world_size,
            join=True,
        )


def test_gather_ok():
    _run("ok")


def test_gather_ignores_stale_shards_from_earlier_run():
    _run("stale")


def test_gather_failure_raises_on_every_rank_without_timeout():
    _run("missing_shard")


if __name__ == "__main__":
    test_gather_ok()
    test_gather_ignores_stale_shards_from_earlier_run()
    test_gather_failure_raises_on_every_rank_without_timeout()
