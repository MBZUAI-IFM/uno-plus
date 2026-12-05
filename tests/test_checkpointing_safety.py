"""Checkpoint completion marker, pruning and the async-checkpointing guard."""
from pathlib import Path
from unittest.mock import patch

import pytest

from xllm import checkpointing as ckpt


def _make_ckpt(folder: Path, step: int, complete: bool) -> Path:
    path = ckpt.get_checkpoint_dir(folder.parent, step)
    path.mkdir(parents=True)
    if complete:
        ckpt.write_checkpoint_marker(path, "{}")
    return path


def test_async_checkpointing_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not crash-safe"):
        ckpt.make_checkpointer(
            async_checkpointing=True, dump_dir=str(tmp_path), cfg=None,
            global_rank=0, world_size=1,
        )


def test_marker_write_is_atomic(tmp_path):
    marker = ckpt.write_checkpoint_marker(tmp_path, '{"a": 1}')
    assert marker == tmp_path / ckpt.CHECKPOINT_MARKER
    assert marker.read_text() == '{"a": 1}'
    assert sorted(p.name for p in tmp_path.iterdir()) == [ckpt.CHECKPOINT_MARKER]

    # A failure before the rename leaves no marker behind (never a partial one).
    other = tmp_path / "other"
    other.mkdir()
    with patch.object(ckpt.os, "replace", side_effect=OSError("boom")):
        with pytest.raises(OSError):
            ckpt.write_checkpoint_marker(other, "{}")
    assert not ckpt.is_complete_checkpoint(other)
    assert list(other.iterdir()) == []

    # Overwriting an existing marker replaces it whole.
    ckpt.write_checkpoint_marker(tmp_path, '{"b": 2}')
    assert marker.read_text() == '{"b": 2}'


def test_sorted_checkpoints_ignore_unparseable_and_unmarked(tmp_path):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    a = _make_ckpt(folder, 100, complete=True)
    b = _make_ckpt(folder, 200, complete=False)
    (folder / "checkpoint_latest").mkdir()
    (folder / "checkpoint_0000300.tmp").write_text("x")
    assert ckpt._get_sorted_checkpoints(folder) == [a, b]
    assert ckpt._get_sorted_checkpoints(folder, complete_only=True) == [a]


def test_pruning_keeps_newest_complete_and_skips_unmarked(tmp_path):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    c100 = _make_ckpt(folder, 100, complete=True)
    c200 = _make_ckpt(folder, 200, complete=True)
    c300 = _make_ckpt(folder, 300, complete=True)
    _make_ckpt(folder, 400, complete=False)  # half-written: never pruned
    c500 = _make_ckpt(folder, 500, complete=True)
    _make_ckpt(folder, 600, complete=False)  # stale higher step: no assert, untouched
    to_delete = ckpt.checkpoints_to_prune(folder, c500, keep_last=2)
    assert to_delete == [c100, c200]
    assert c300 not in to_delete and c500 not in to_delete


def test_pruning_keeps_current_with_stale_higher_complete_dir(tmp_path):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    c100 = _make_ckpt(folder, 100, complete=True)
    c200 = _make_ckpt(folder, 200, complete=True)
    c300 = _make_ckpt(folder, 300, complete=True)
    _make_ckpt(folder, 900, complete=True)
    to_delete = ckpt.checkpoints_to_prune(folder, c300, keep_last=1)
    assert to_delete == [c100, c200]


def test_pruning_keeps_every_step_multiples(tmp_path):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    steps = [100, 200, 300, 400, 500]
    dirs = {s: _make_ckpt(folder, s, complete=True) for s in steps}
    to_delete = ckpt.checkpoints_to_prune(
        folder, dirs[500], keep_last=1, keep_checkpoint_every_step=200,
    )
    assert to_delete == [dirs[100], dirs[300]]


def _fake_full_ckpt(folder: Path, step: int, complete: bool) -> Path:
    """A checkpoint dir with the layout the resume path checks."""
    path = _make_ckpt(folder, step, complete=False)
    (path / ckpt.sharded_model_dir(0)).mkdir()
    (path / ckpt.sharded_optim_dir(0)).mkdir()
    (path / ckpt.sharded_optim_dir(0) / ckpt.sharded_optim_name(0)).write_text("o")
    (path / ckpt.training_state_dir()).mkdir()
    (path / ckpt.training_state_dir() / ckpt.training_state_name(0)).write_text("t")
    if complete:
        ckpt.write_checkpoint_marker(path, "{}")
    return path


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_latest_checkpoint_skips_unmarked_without_deleting(tmp_path, caplog, strict, rank):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    c100 = _make_ckpt(folder, 100, complete=True)
    c200 = _make_ckpt(folder, 200, complete=False)
    c300 = _make_ckpt(folder, 300, complete=False)
    with caplog.at_level("WARNING"):
        assert ckpt.get_latest_checkpoint_path(str(tmp_path), rank, strict=strict) == str(c100)
    assert c200.exists() and c300.exists()
    assert "checkpoint_0000300" in caplog.text and "Nothing is deleted" in caplog.text


def test_latest_checkpoint_strict_without_any_complete_raises(tmp_path):
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    c100 = _make_ckpt(folder, 100, complete=False)
    with pytest.raises(RuntimeError, match="No complete checkpoint"):
        ckpt.get_latest_checkpoint_path(str(tmp_path), 0, strict=True)
    assert ckpt.get_latest_checkpoint_path(str(tmp_path), 0, strict=False) is None
    assert c100.exists()


def test_resume_falls_back_past_half_written_newest_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(ckpt, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "0")
    folder = tmp_path / ckpt.CHECKPOINT_FOLDER_NAME
    _fake_full_ckpt(folder, 34, complete=True)
    c35 = _fake_full_ckpt(folder, 35, complete=True)
    c36 = _fake_full_ckpt(folder, 36, complete=False)  # crash during the dump
    (c36 / ckpt.training_state_dir() / ckpt.training_state_name(0)).unlink()

    # A non-zero rank resolves the same checkpoint and moves nothing.
    model, optim, state = ckpt.get_latest_checkpoint_paths_for_sharded_states(
        str(tmp_path), global_rank=1, fully_sharded_size=None,
        dcp_for_optimizer=True, world_size=1,
    )
    assert model.parent == c35 and c36.exists()

    model, optim, state = ckpt.get_latest_checkpoint_paths_for_sharded_states(
        str(tmp_path), global_rank=0, fully_sharded_size=None,
        dcp_for_optimizer=True, world_size=1,
    )
    assert model == c35 / ckpt.sharded_model_dir(0)
    assert optim == c35 / ckpt.sharded_optim_dir(0)
    assert state == c35 / ckpt.training_state_dir() / ckpt.training_state_name(0)
    # Rank 0 renamed (did not delete) the half-written dir, so the resumed run
    # can dump step 36 again; the scans ignore the renamed dir.
    assert not c36.exists()
    renamed = folder / "checkpoint_0000036.incomplete-resume_4242_0"
    assert renamed.is_dir()
    assert (renamed / ckpt.sharded_model_dir(0)).is_dir()
    assert ckpt._get_sorted_checkpoints(folder)[-1] == c35
    assert ckpt.get_latest_checkpoint_path(str(tmp_path), 0, strict=True) == str(c35)

    # A second crash at the same step does not collide with the first leftover.
    c36b = _make_ckpt(folder, 36, complete=False)
    moved = ckpt.quarantine_incomplete_checkpoints_after(c35)
    assert moved == [folder / "checkpoint_0000036.incomplete-resume_4242_0-1"]
    assert not c36b.exists() and renamed.is_dir()


def test_prune_keeps_every_period_from_several_policies(tmp_path):
    from types import SimpleNamespace

    from xllm.checkpointing import checkpoint_keep_periods, checkpoints_to_prune

    folder = tmp_path / "checkpoints"
    steps = list(range(36, 36 * 30 + 1, 36))
    for step in steps:
        d = folder / f"checkpoint_{step:07d}"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
    current = folder / f"checkpoint_{steps[-1]:07d}"
    cfg = SimpleNamespace(keep_eval_checkpoints=True, eval_freq=360, keep_checkpoint_every=504)
    periods = checkpoint_keep_periods(cfg)
    assert periods == [360, 504]
    pruned = {int(p.name.split("_")[1]) for p in checkpoints_to_prune(folder, current, 3, periods)}
    kept = set(steps) - pruned
    assert {s for s in steps if s % 360 == 0} <= kept
    assert {s for s in steps if s % 504 == 0} <= kept
    assert set(steps[-3:]) <= kept
    assert all(s % 360 and s % 504 for s in pruned)


def test_keep_checkpoint_every_must_align_with_dump_freq():
    from xllm.checkpointing import checkpoint_keep_periods
    from types import SimpleNamespace

    assert checkpoint_keep_periods(SimpleNamespace(keep_eval_checkpoints=False, eval_freq=-1, keep_checkpoint_every=-1)) == []
