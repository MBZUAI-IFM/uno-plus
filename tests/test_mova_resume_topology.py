"""Resume at a different data-parallel size: Arrow cursor, training state, optimizer guard."""
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from trainers.mova import train_mova_xllm_lora_sharded as trainer
from xllm.checkpointing import (
    resolve_training_state_path,
    sharded_optim_name,
    torch_save_optimizer_layout_mismatch,
    training_state_dir,
    training_state_name,
)
from xllm.data.iterator.mova_arrow import MoVAArrowIterator

# Rows are tagged by their global index (stored as the first token + 1, since
# token 0 would still be valid but this keeps padding (-1) distinct).
SHARD_SIZES = ((5, 4), (7,), (3, 6))  # record batches per shard
N_ROWS = sum(sum(sizes) for sizes in SHARD_SIZES)
VOCAB = N_ROWS + 10


def _write_dataset(root: Path) -> None:
    row = 0
    for shard, batch_sizes in enumerate(SHARD_SIZES):
        batches = []
        for n in batch_sizes:
            ids = [[row + i + 1, 1] for i in range(n)]
            labels = [[-100, 1] for _ in range(n)]
            batches.append(pa.record_batch({"input_ids": ids, "labels": labels}))
            row += n
        with (root / f"part{shard:02d}.arrow").open("wb") as handle:
            with ipc.new_stream(handle, batches[0].schema) as writer:
                for batch in batches:
                    writer.write_batch(batch)


def _make(root, rank, world_size, batch_size):
    return MoVAArrowIterator(root, batch_size, 4, VOCAB, rank=rank, world_size=world_size)


def _take(iterators, steps):
    rows = []
    for _ in range(steps):
        for it in iterators:
            batch = next(it)
            rows.extend(int(v) - 1 for v in batch.x[:, 0])
    return rows


def _run_resume(old_world, new_world, steps_before, steps_after, batch_size=2,
                drop_global_field=False, source_rank=0):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        before = [_make(root, r, old_world, batch_size) for r in range(old_world)]
        rows = _take(before, steps_before)
        positions = [it.get_position() for it in before]
        frontiers = {p["global_next_row"] for p in positions}
        assert frontiers == {old_world * batch_size * steps_before}
        position = dict(positions[source_rank])
        if drop_global_field:
            del position["global_next_row"]
        after = [_make(root, r, new_world, batch_size) for r in range(new_world)]
        for it in after:
            it.set_position(position)
        rows += _take(after, steps_after)
        total = old_world * batch_size * steps_before + new_world * batch_size * steps_after
        # Every global row index below the final frontier is consumed exactly
        # once per pass over the data: no repeats and no gaps across the resume.
        assert sorted(rows) == sorted(g % N_ROWS for g in range(total))
        frontier = {it.get_position()["global_next_row"] for it in after}
        assert frontier == {total}
        return after


@pytest.mark.parametrize("new_world", [2, 8])
def test_arrow_resume_changes_world_size_without_repeat_or_gap(new_world):
    _run_resume(4, new_world, steps_before=2, steps_after=1)


@pytest.mark.parametrize("new_world", [2, 8])
def test_arrow_resume_changes_world_size_across_epoch_boundary(new_world):
    # 4 ranks * 2 rows * 3 steps = 24 rows of 25, then wrap into epoch 1.
    after = _run_resume(4, new_world, steps_before=3, steps_after=3)
    assert all(it.epoch >= 1 for it in after)


@pytest.mark.parametrize("new_world", [4, 2, 8])
def test_arrow_resume_old_position_without_global_frontier(new_world):
    _run_resume(4, new_world, steps_before=2, steps_after=1, drop_global_field=True)


def test_arrow_resume_same_world_size_from_any_rank_without_epoch_wrap():
    for rank in range(4):
        _run_resume(4, 4, steps_before=1, steps_after=2, source_rank=rank)


def test_arrow_resume_rejects_dataset_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        position = _make(root, 0, 4, 2).get_position()
        position["seq_len"] = 8
        with pytest.raises(ValueError, match="seq_len"):
            _make(root, 0, 2, 2).set_position(position)


def test_arrow_resume_rescales_per_rank_counters():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_dataset(root)
        it = _make(root, 0, 4, 2)
        next(it)
        position = it.get_position()
        resumed = _make(root, 1, 2, 2)
        resumed.set_position(position)
        assert resumed.consumed_rows == position["consumed_rows"] * 2
        assert resumed.next_row == position["global_next_row"] + 1


def _write_training_states(root: Path, world_size: int) -> Path:
    state_dir = root / training_state_dir()
    state_dir.mkdir(parents=True)
    for rank in range(world_size):
        (state_dir / training_state_name(rank)).write_bytes(b"x")
    return state_dir


def test_training_state_path_uses_own_file_at_same_world_size():
    with tempfile.TemporaryDirectory() as tmp:
        state_dir = _write_training_states(Path(tmp), 4)
        assert resolve_training_state_path(Path(tmp), 3, 4) == state_dir / training_state_name(3)


@pytest.mark.parametrize("new_world, rank", [(8, 6), (2, 1), (8, 3)])
def test_training_state_path_reads_rank0_when_world_size_changes(new_world, rank):
    with tempfile.TemporaryDirectory() as tmp:
        state_dir = _write_training_states(Path(tmp), 4)
        assert resolve_training_state_path(Path(tmp), rank, new_world) == state_dir / training_state_name(0)


class _PlainIterator:
    pass


def _topology(world_size, **overrides):
    topology = dict(
        world_size=world_size, data_parallel_size=world_size, model_parallel_size=1,
        context_parallel_size=1, fully_sharded_size=world_size, replicated_size=1,
        gradient_accumulation_steps=1, batch_size=2,
    )
    topology.update(overrides)
    return topology


def test_resume_topology_rejects_non_arrow_position_after_world_size_change():
    with pytest.raises(ValueError, match="cannot be redistributed"):
        trainer.check_resume_topology(_topology(4), 4, _topology(8), _PlainIterator())
    # Old checkpoints without stored topology: inferred from the file count.
    with pytest.raises(ValueError, match="cannot be redistributed"):
        trainer.check_resume_topology(None, 4, _topology(8), _PlainIterator())
    assert trainer.check_resume_topology(None, 8, _topology(8), _PlainIterator()) is False


def test_resume_topology_allows_arrow_world_size_change():
    arrow = MoVAArrowIterator.__new__(MoVAArrowIterator)
    assert trainer.check_resume_topology(_topology(4), 4, _topology(8), arrow) is True
    assert trainer.check_resume_topology(None, 4, _topology(2), arrow) is True


def test_resume_topology_rejects_tensor_parallel_change():
    arrow = MoVAArrowIterator.__new__(MoVAArrowIterator)
    with pytest.raises(ValueError, match="model_parallel_size"):
        trainer.check_resume_topology(
            _topology(8, model_parallel_size=2), 8, _topology(8), arrow
        )


def _optim_dir(root: Path, master_ranks) -> Path:
    optim_dir = root / "optimizer.tp00"
    optim_dir.mkdir()
    for rank in master_ranks:
        (optim_dir / sharded_optim_name(rank)).write_bytes(b"x")
    return optim_dir


def test_torch_save_optimizer_guard_matches_saved_layout():
    with tempfile.TemporaryDirectory() as tmp:
        # fully_sharded_size=2, two replicas: masters are global ranks 0 and 2.
        optim_dir = _optim_dir(Path(tmp), [0, 2])
        assert torch_save_optimizer_layout_mismatch(optim_dir, 2, 2, 1, 0) is None


def test_torch_save_optimizer_guard_detects_replica_count_change():
    with tempfile.TemporaryDirectory() as tmp:
        optim_dir = _optim_dir(Path(tmp), [0, 2])
        # Same shard count but one replica: rank 1 would read optim00001 (absent),
        # and with four replicas rank 4 would read optim00004.
        assert torch_save_optimizer_layout_mismatch(optim_dir, 2, 1, 1, 0) is not None
        assert torch_save_optimizer_layout_mismatch(optim_dir, 2, 4, 1, 0) is not None
        # Shard count change.
        assert torch_save_optimizer_layout_mismatch(optim_dir, 4, 2, 1, 0) is not None


def test_torch_save_optimizer_guard_with_tensor_parallel():
    with tempfile.TemporaryDirectory() as tmp:
        # tp rank 1 of mp=2, fs=2, R=3: masters 0*6+1 and 1*6+1.
        optim_dir = _optim_dir(Path(tmp), [1, 7])
        assert torch_save_optimizer_layout_mismatch(optim_dir, 2, 3, 2, 1) is None
        assert torch_save_optimizer_layout_mismatch(optim_dir, 2, 2, 2, 1) is not None
