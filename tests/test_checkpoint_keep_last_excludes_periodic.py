"""Rolling checkpoint retention with permanently kept periodic steps (XLLM_KEEP_LAST_EXCLUDES_PERIODIC)."""

from pathlib import Path

from xllm.checkpointing import CHECKPOINT_MARKER, checkpoints_to_prune, get_checkpoint_dir


def _simulate(tmp_path: Path, monkeypatch, *, excludes: bool, keep_last: int, every: int, dump: int, steps: int):
    monkeypatch.setenv("XLLM_KEEP_LAST_EXCLUDES_PERIODIC", "1" if excludes else "0")
    kept_after = {}
    for step in range(dump, steps + 1, dump):
        ckpt = get_checkpoint_dir(tmp_path, step)
        ckpt.mkdir(parents=True)
        (ckpt / CHECKPOINT_MARKER).write_text("{}")
        for path in checkpoints_to_prune(ckpt.parent, ckpt, keep_last, every):
            (path / CHECKPOINT_MARKER).unlink()
            path.rmdir()
        kept_after[step] = sorted(int(p.name.split("_")[-1]) for p in ckpt.parent.iterdir())
    return kept_after


def test_rolling_four_plus_permanent_multiples(tmp_path, monkeypatch):
    kept = _simulate(tmp_path, monkeypatch, excludes=True, keep_last=4, every=3125, dump=125, steps=9375)
    for step, steps_kept in kept.items():
        permanent = [s for s in range(3125, step + 1, 3125)]
        rolling = [s for s in range(125, step + 1, 125) if s % 3125 != 0][-4:]
        assert steps_kept == sorted(set(permanent) | set(rolling)), step
    assert kept[9375] == [3125, 6250, 8875, 9000, 9125, 9250, 9375]
    assert kept[3250] == [2750, 2875, 3000, 3125, 3250]


def test_default_policy_unchanged(tmp_path, monkeypatch):
    kept = _simulate(tmp_path, monkeypatch, excludes=False, keep_last=4, every=3125, dump=125, steps=3500)
    # Original policy: the 4 newest overall (periodic ones included) + periodic multiples.
    assert kept[3125] == [2750, 2875, 3000, 3125]
    assert kept[3500] == [3125, 3250, 3375, 3500]
