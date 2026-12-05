from types import SimpleNamespace

import pytest

from trainers.mova.train_mova_xllm_lora_sharded import (
    scheduler_step_for_global_step,
    select_training_block_size,
    staged_phase_start_steps,
)


def _cfg(choices="2,4,8", schedule="staged"):
    return SimpleNamespace(
        block_size_choices=choices,
        block_size_choice_seed=42,
        block_size=4,
        block_size_schedule=schedule,
    )


def test_staged_schedule_uses_expected_2384_step_phases():
    cfg = _cfg()
    values = [
        select_training_block_size(cfg, step, total_steps=2384)
        for step in range(2384)
    ]
    assert values[:795] == [2] * 795
    assert values[795:1590] == [4] * 795
    assert values[1590:] == [8] * 794
    assert staged_phase_start_steps(cfg, 2384) == (795, 1590)


def test_staged_phase_start_steps_support_equal_phases():
    assert staged_phase_start_steps(_cfg(), 1359) == (453, 906)


def test_phase_reset_rejects_balanced_schedule():
    with pytest.raises(ValueError, match="requires staged"):
        staged_phase_start_steps(_cfg(schedule="balanced"), 2384)


@pytest.mark.parametrize(
    ("global_step", "expected_scheduler_step"),
    [
        (0, 0),
        (794, 794),
        (795, 795),
        (796, 1),
        (1589, 794),
        (1590, 795),
        (1591, 1),
        (2384, 794),
    ],
)
def test_scheduler_step_for_staged_resume(global_step, expected_scheduler_step):
    assert scheduler_step_for_global_step(global_step, (795, 1590)) == expected_scheduler_step


def test_scheduler_step_without_resets_matches_global_step():
    assert scheduler_step_for_global_step(1590) == 1590


def test_negative_global_step_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        scheduler_step_for_global_step(-1, (795, 1590))
