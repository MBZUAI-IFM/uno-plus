"""Non-finite grad-norm guard and real-token counting in the training loops."""
import inspect
import logging
import math

import numpy as np
import pytest
import torch

from trainers.dense import train_bbq_xllm_lora_sharded as bbq_trainer
from trainers.mova import train_mova_xllm_lora_sharded as mova_trainer
from xllm.monitor import Timings
from xllm.train_step_guards import NonFiniteGradGuard, count_real_tokens

TRAINERS = [mova_trainer, bbq_trainer]
TRAINER_IDS = ["mova", "bbq"]


def _loop_source(trainer):
    """Source of the function holding the trainer's step loop."""
    loop = getattr(trainer, "_run_training", None) or trainer.main
    return inspect.getsource(loop)


# ── Non-finite guard ───────────────────────────────────────────────────────


def test_guard_passes_finite_and_skips_nonfinite(caplog):
    guard = NonFiniteGradGuard(max_consecutive=3)
    assert not guard.should_skip(1.5, step=1)
    with caplog.at_level(logging.WARNING):
        assert guard.should_skip(float("nan"), step=2)
    assert "step 2" in caplog.text
    assert guard.should_skip(float("inf"), step=2)
    assert (guard.consecutive, guard.total) == (2, 2)
    # A finite step resets the consecutive count but not the total.
    assert not guard.should_skip(0.7, step=2)
    assert (guard.consecutive, guard.total) == (0, 2)


def test_guard_aborts_after_max_consecutive():
    guard = NonFiniteGradGuard(max_consecutive=2)
    assert guard.should_skip(float("nan"), step=5)
    with pytest.raises(FloatingPointError, match="2 consecutive steps at step 5"):
        guard.should_skip(float("-inf"), step=5)


def test_guard_rejects_bad_limit():
    with pytest.raises(ValueError):
        NonFiniteGradGuard(max_consecutive=0)


def _guarded_step(model, optimizer, guard, step):
    """The trainers' order: clip -> guard -> optimizer.step -> zero_grad."""
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))
    if guard.should_skip(grad_norm, step + 1):
        optimizer.zero_grad()
        return step
    optimizer.step()
    optimizer.zero_grad()
    return step + 1


def test_guarded_loop_never_writes_nonfinite_weights():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    guard = NonFiniteGradGuard(max_consecutive=3)
    x = torch.randn(8, 4)
    step = 0

    model(x).sum().backward()
    step = _guarded_step(model, optimizer, guard, step)
    assert step == 1
    before = [p.detach().clone() for p in model.parameters()]

    # A NaN microbatch: the step is skipped, weights are untouched and the
    # poisoned gradients do not leak into the next step.
    (model(x).sum() * float("nan")).backward()
    step = _guarded_step(model, optimizer, guard, step)
    assert step == 1
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b)
        assert p.grad is None or torch.count_nonzero(p.grad) == 0

    model(x).sum().backward()
    step = _guarded_step(model, optimizer, guard, step)
    assert step == 2
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert guard.consecutive == 0 and guard.total == 1


@pytest.mark.parametrize("trainer", TRAINERS, ids=TRAINER_IDS)
def test_trainer_loop_guards_step_and_clears_overflow_grads(trainer):
    source = _loop_source(trainer)
    guard = source.index("nonfinite_guard.should_skip(grad_norm")
    step = source.index("optimizer.step()")
    assert guard < step
    # Both skip paths drop the gradients before `continue`.
    overflow = source[source.index("if overflow:"):guard]
    assert "optimizer.zero_grad()" in overflow and "continue" in overflow
    skip = source[guard:step]
    assert "optimizer.zero_grad()" in skip and "continue" in skip


# ── Real-token counting ────────────────────────────────────────────────────


def test_count_real_tokens_excludes_padding():
    x = np.array([[5, 6, 7, -1, -1], [8, -1, -1, -1, -1]])
    assert x.size == 10
    assert count_real_tokens(x) == 4
    # Iterators that pad with the tokenizer's pad id.
    x0 = np.array([[5, 6, 0, 0], [7, 0, 0, 0]])
    assert count_real_tokens(x0, pad_id=0) == 3
    assert count_real_tokens(x0, pad_id=-1) == 8
    assert count_real_tokens(x0, pad_id=None) == 8


def _scheduler():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


class _Iterator:
    def __init__(self):
        self.position = None

    def get_position(self):
        return [0, 0]

    def set_position(self, position):
        self.position = position

    def set_position_after_consumed(self, position):
        self.position = position


@pytest.mark.parametrize("trainer", TRAINERS, ids=TRAINER_IDS)
def test_real_token_count_survives_resume(trainer, monkeypatch, caplog):
    monkeypatch.setattr(trainer, "get_sharded_optimizer_state", lambda *a, **k: {})
    # BBQ also saves the CUDA RNG state; there is no GPU here.
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: torch.zeros(1))
    state = trainer.State(step=0, scale=1.0, scale_updates=0, clip_cumulative=0)
    assert state.n_real_tokens == 0
    state.n_real_tokens = 123_456
    saved = trainer.get_optim_state(
        model=None, optimizer=None, dcp=False, scheduler=_scheduler(),
        state=state, data_iterator=_Iterator(), timings=Timings(),
    )[1]
    assert saved["n_real_tokens"] == 123_456

    restored = trainer.State(step=0, scale=1.0, scale_updates=0, clip_cumulative=0)
    opt_cfg = type("Opt", (), {"lr": 1.0})()
    trainer.set_optim_state(_scheduler(), dict(saved), restored, _Iterator(), Timings(), opt_cfg)
    assert restored.n_real_tokens == 123_456

    # Checkpoints written before real-token counting resume with a warning.
    old = dict(saved)
    del old["n_real_tokens"]
    restored = trainer.State(step=0, scale=1.0, scale_updates=0, clip_cumulative=0)
    with caplog.at_level(logging.WARNING):
        trainer.set_optim_state(_scheduler(), old, restored, _Iterator(), Timings(), opt_cfg)
    assert restored.n_real_tokens == 0
    assert "no n_real_tokens" in caplog.text


@pytest.mark.parametrize("trainer", TRAINERS, ids=TRAINER_IDS)
def test_trainer_logs_real_tokens_and_keeps_positions(trainer):
    source = _loop_source(trainer)
    assert "y.nelement()" in source and "last_npos += y.nelement()" in source
    assert "count_real_tokens(batch.x" in source
    for key in ('"n_tokens"', '"n_positions"', '"wps"', '"positions_per_s"',
                '"total_train_token"', '"total_train_positions"'):
        assert key in source, key
    assert "wps = window_real_tokens" in source
    assert "total_train_token = float(state.n_real_tokens)" in source


def test_padded_positions_overstate_real_tokens_on_arrow_rows(tmp_path):
    # Rows like the 16-node MoVA run's (~4.4k real tokens in a 16k padded row) give the
    # ~3.7x gap between the old n_tokens and the real count.
    seq_len = 16384
    x = np.full((4, seq_len), -1, dtype=np.int64)
    for r, n in enumerate((4000, 4400, 4600, 4588)):
        x[r, :n] = 7
    real = count_real_tokens(x)
    assert real == 17588
    assert math.isclose(x.size / real, 3.726, rel_tol=1e-3)
