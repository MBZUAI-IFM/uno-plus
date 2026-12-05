from types import SimpleNamespace

import pytest

from trainers.dense.train_bbq_xllm_lora_sharded import (
    parse_checkpoint_steps,
    parse_block_size_choices,
    scheduler_step_for_global_step,
    select_training_block_size,
    staged_phase_start_steps,
)


def _cfg(choices="2,4,8", seed=42, block_size=4, schedule="balanced"):
    return SimpleNamespace(
        block_size_choices=choices,
        block_size_choice_seed=seed,
        block_size=block_size,
        block_size_schedule=schedule,
    )


def test_parse_block_size_choices():
    assert parse_block_size_choices("") == ()
    assert parse_block_size_choices("2, 4,8") == (2, 4, 8)
    with pytest.raises(ValueError):
        parse_block_size_choices("2,0,8")
    with pytest.raises(ValueError):
        parse_block_size_choices("2,4,2")


def test_mixed_schedule_is_deterministic_and_balanced():
    cfg = _cfg()
    first = [select_training_block_size(cfg, step) for step in range(1359)]
    second = [select_training_block_size(cfg, step) for step in range(1359)]
    assert first == second
    assert set(first) == {2, 4, 8}
    assert {size: first.count(size) for size in (2, 4, 8)} == {
        2: 453,
        4: 453,
        8: 453,
    }
    for start in range(0, 1359, 3):
        assert set(first[start : start + 3]) == {2, 4, 8}


def test_empty_schedule_preserves_fixed_block_size():
    cfg = _cfg(choices="", block_size=4)
    assert select_training_block_size(cfg, 0) == 4
    assert select_training_block_size(cfg, 100) == 4


def test_staged_schedule_uses_three_equal_phases():
    cfg = _cfg(schedule="staged")
    values = [
        select_training_block_size(cfg, step, total_steps=1359)
        for step in range(1359)
    ]
    assert values[:453] == [2] * 453
    assert values[453:906] == [4] * 453
    assert values[906:] == [8] * 453


def test_staged_phase_start_steps_support_uneven_total():
    cfg = _cfg(schedule="staged")
    assert staged_phase_start_steps(cfg, 1359) == (453, 906)
    assert staged_phase_start_steps(cfg, 1358) == (453, 906)


def test_phase_reset_rejects_non_staged_schedule():
    with pytest.raises(ValueError, match="requires staged"):
        staged_phase_start_steps(_cfg(schedule="balanced"), 1358)


@pytest.mark.parametrize(
    ("global_step", "expected_scheduler_step"),
    [
        (0, 0),
        (452, 452),
        (453, 453),
        (454, 1),
        (905, 452),
        (906, 453),
        (907, 1),
        (1358, 452),
    ],
)
def test_scheduler_step_for_staged_resume(global_step, expected_scheduler_step):
    assert scheduler_step_for_global_step(global_step, (453, 906)) == expected_scheduler_step


def test_scheduler_step_without_phase_resets_matches_global_step():
    assert scheduler_step_for_global_step(906) == 906


def test_explicit_checkpoint_steps():
    assert parse_checkpoint_steps(
        "226,453,679,906,1132,1359", 1359
    ) == (226, 453, 679, 906, 1132, 1359)
    with pytest.raises(ValueError):
        parse_checkpoint_steps("453,226", 1359)
    with pytest.raises(ValueError):
        parse_checkpoint_steps("226,1360", 1359)
