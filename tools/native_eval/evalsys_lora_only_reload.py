#!/usr/bin/env python3
"""Let eval.py reload LoRA-only checkpoints (save_base_weights=false).

`xllm/reloading.py:reload_fsdp_from_state` does one `dist_ckpt.load` of the full
model state from the checkpoint.  A LoRA-only checkpoint holds only the 672
`.lora_` tensors, so that load dies with "Missing key in checkpoint state_dict"
on the first base tensor.

This patch mirrors the trainer's resume path exactly (same helper functions,
imported from train_mova_xllm_lora_sharded.py):
  1. load the frozen base from `base_model_dir` (config.json of the checkpoint,
     or $EVALSYS_BASE_MODEL_DIR), aliasing `.base_layer.` keys
     (`_base_checkpoint_load_state_for_lora`, as `_load_base_model_weights`);
  2. load only the keys the checkpoint holds
     (`_restrict_state_dict_to_checkpoint`) and merge.

Full checkpoints (any non-LoRA key present) go through the original function
untouched.  Import this module before `eval.main` runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch.distributed.checkpoint as dist_ckpt

import xllm.reloading as _rl

_orig_reload_fsdp_from_state = _rl.reload_fsdp_from_state


def _reload_lora_aware(ckpt_dir, full_state, model, reloaded, global_rank):
    from trainers.mova.train_mova_xllm_lora_sharded import (
        _base_checkpoint_load_state_for_lora,
        _checkpoint_state_dict_keys,
        _restrict_state_dict_to_checkpoint,
    )
    from xllm.checkpointing import get_base_model_checkpoint_path

    ckpt_dir = Path(ckpt_dir)
    mp_rank = _rl.get_parallel_ranks(global_rank)[2]
    model_path = ckpt_dir / _rl.sharded_model_dir(mp_rank)
    keys = None if full_state else _checkpoint_state_dict_keys(model_path)
    if not keys or any(".lora_" not in k for k in keys):
        return _orig_reload_fsdp_from_state(ckpt_dir, full_state, model, reloaded, global_rank)

    base_dir = os.environ.get("EVALSYS_BASE_MODEL_DIR") or json.load(
        open(ckpt_dir / "config.json"))["base_model_dir"]
    if not base_dir:
        raise ValueError(f"{model_path} is LoRA-only and no base_model_dir is known")
    base_path, _ = get_base_model_checkpoint_path(base_dir, global_rank, None, True)
    hsdp_group = _rl.get_hybrid_shard_data_parallel_group()
    _rl.logger.info(f"EVALSYS_LORA_ONLY ckpt={model_path} n_keys={len(keys)} base={base_path}")

    # 1. base weights (same as trainer _load_base_model_weights)
    sd = _rl.get_model_state(model, full_state=False, cpu_offload=True)
    base_sd = _base_checkpoint_load_state_for_lora(sd, base_path)
    dist_ckpt.load(base_sd, checkpoint_id=base_path, process_group=hsdp_group)
    _rl.set_model_state(model, sd, full_state=False, cpu_offload=True)
    del sd, base_sd

    # 2. LoRA tensors from the checkpoint, merged over the base
    sd = _rl.get_model_state(model, full_state=False, cpu_offload=True)
    lsd = _restrict_state_dict_to_checkpoint(sd, model_path)
    n_lora = len(lsd)
    dist_ckpt.load(lsd, checkpoint_id=model_path, process_group=hsdp_group)
    sd.update(lsd)
    _rl.set_model_state(model, sd, full_state=False, cpu_offload=True)
    del sd, lsd
    _rl.logger.info(f"EVALSYS_LORA_ONLY reloaded base + {n_lora} LoRA tensors")


_rl.reload_fsdp_from_state = _reload_lora_aware
