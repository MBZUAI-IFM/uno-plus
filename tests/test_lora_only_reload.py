"""LoRA-only checkpoint reload for evaluation (xllm.reloading), on one CPU process."""

import pytest
import torch
import torch.distributed.checkpoint as dist_ckpt

import xllm.checkpointing as checkpointing
import xllm.lora_checkpoint as lora_checkpoint
import xllm.reloading as reloading
from xllm.checkpointing import full_model_dir, sharded_model_dir
from xllm.reloading import ReloadedConf, reload_fsdp_from_state

from tiny_transformer import build_tiny_mova


@pytest.fixture(autouse=True)
def single_process(monkeypatch):
    """Stand-ins for the model-parallel / HSDP state a real eval initialises."""
    monkeypatch.setattr(reloading, "get_parallel_ranks", lambda rank: (0, 0, 0))
    for name in ("get_data_parallel_world_size", "get_context_parallel_world_size",
                 "get_model_parallel_world_size"):
        monkeypatch.setattr(reloading, name, lambda: 1)
    monkeypatch.setattr(reloading, "get_hybrid_shard_data_parallel_group", lambda: None)
    monkeypatch.setattr(lora_checkpoint, "get_hybrid_shard_data_parallel_group", lambda: None)
    monkeypatch.setattr(checkpointing, "get_model_parallel_rank", lambda: 0)


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _reloaded(cfg):
    return ReloadedConf(world_size=1, dp_world_size=1, mp_world_size=1, cp_world_size=1,
                        dtype="fp32", cfg=cfg)


def _write_base_and_lora(tmp_path, source):
    state = _state(source)
    assert any(".base_layer." in k for k in state)
    lora = {k: v for k, v in state.items() if ".lora_" in k}
    base = {k.replace(".base_layer.", "."): v for k, v in state.items() if ".lora_" not in k}
    assert lora and base
    base_dir, ckpt_dir = tmp_path / "base", tmp_path / "ckpt"
    # A converted base model ships full_model.tpXX only (no sharded state).
    dist_ckpt.save(base, checkpoint_id=base_dir / full_model_dir(0))
    dist_ckpt.save(lora, checkpoint_id=ckpt_dir / sharded_model_dir(0))
    return base_dir, ckpt_dir


def _assert_same_state(model, expected):
    got = _state(model)
    assert got.keys() == expected.keys()
    for k in expected:
        torch.testing.assert_close(got[k], expected[k], msg=k)


SHARED_EXPERT_LORA = dict(lora_expert_mode="shared", lora_targets="wq,wk,wv,wo,fc1,fc2,fc3,experts")


@pytest.mark.parametrize("model_kwargs", [{}, SHARED_EXPERT_LORA], ids=["per_expert", "shared"])
def test_lora_only_checkpoint_loads_base_then_lora(tmp_path, model_kwargs):
    source = build_tiny_mova(seed=0, **model_kwargs)
    base_dir, ckpt_dir = _write_base_and_lora(tmp_path, source)
    assert lora_checkpoint.is_lora_only_checkpoint(ckpt_dir / sharded_model_dir(0))
    assert not lora_checkpoint.is_lora_only_checkpoint(base_dir / full_model_dir(0))
    if model_kwargs:
        keys = set(_state(source))
        assert "layers.1.moe.experts.lora_a1" in keys
        assert "layers.1.moe.experts.base_layer.weight1" in keys

    target = build_tiny_mova(seed=1, **model_kwargs)
    before, expected = _state(target), _state(source)
    assert any(not torch.equal(before[k], expected[k]) for k in expected if ".lora_" in k)
    assert any(not torch.equal(before[k], expected[k]) for k in expected if ".lora_" not in k)
    reload_fsdp_from_state(ckpt_dir, False, target, _reloaded({"base_model_dir": str(base_dir)}), 0)
    _assert_same_state(target, expected)


def test_explicit_base_model_dir_overrides_config(tmp_path):
    source = build_tiny_mova(seed=0)
    base_dir, ckpt_dir = _write_base_and_lora(tmp_path, source)
    target = build_tiny_mova(seed=1)
    reload_fsdp_from_state(ckpt_dir, False, target, _reloaded({"base_model_dir": "/nonexistent"}), 0,
                           base_model_dir=str(base_dir))
    _assert_same_state(target, _state(source))


def test_lora_only_checkpoint_without_base_dir_is_refused(tmp_path):
    _, ckpt_dir = _write_base_and_lora(tmp_path, build_tiny_mova(seed=0))
    with pytest.raises(ValueError, match="only LoRA tensors"):
        reload_fsdp_from_state(ckpt_dir, False, build_tiny_mova(seed=1), _reloaded({}), 0)


def test_full_checkpoint_still_loads_directly(tmp_path, monkeypatch):
    source = build_tiny_mova(seed=0)
    ckpt_dir = tmp_path / "ckpt"
    dist_ckpt.save(_state(source), checkpoint_id=ckpt_dir / sharded_model_dir(0))

    def no_base(*args, **kwargs):
        raise AssertionError("a full checkpoint must not load the base model")

    monkeypatch.setattr(reloading, "load_base_model_weights", no_base)
    target = build_tiny_mova(seed=1)
    reload_fsdp_from_state(ckpt_dir, False, target, _reloaded({"base_model_dir": "/nonexistent"}), 0)
    _assert_same_state(target, _state(source))


def test_trainer_uses_shared_helpers():
    trainer = pytest.importorskip("trainers.mova.train_mova_xllm_lora_sharded")
    assert trainer._checkpoint_state_dict_keys is lora_checkpoint.checkpoint_state_dict_keys
    assert trainer._restrict_state_dict_to_checkpoint is lora_checkpoint.restrict_state_dict_to_checkpoint
    assert trainer._base_checkpoint_load_state_for_lora is lora_checkpoint.base_checkpoint_load_state_for_lora
    assert trainer.load_base_model_weights is lora_checkpoint.load_base_model_weights
