"""Loading LoRA checkpoints that may not contain the frozen base weights.

A LoRA run may save only its adapter tensors (``save_base_weights=false``); the
frozen base then has to come from the base model directory the run started
from. These helpers are shared by the MoVA LoRA trainer (resume) and by
``xllm.reloading`` (evaluation).
"""

import pickle
from logging import getLogger
from pathlib import Path
from typing import Any, Dict, Optional

import torch.distributed.checkpoint as dist_ckpt

from xllm.checkpointing import get_base_model_checkpoint_path
from xllm.distributed import get_hybrid_shard_data_parallel_group
from xllm.utils import get_model_state, set_model_state

logger = getLogger()


def is_lora_key(key: str) -> bool:
    return ".lora_" in key or ".lora_dropout" in key


# Trainable heads that sit next to the LoRA adapters (BBQ/MoVA rectifier and
# confidence head). Like LoRA tensors they are absent from the base checkpoint
# and are part of a LoRA-only run checkpoint.
ADAPTER_HEAD_PREFIXES = ("rectifier.", "confidence_head.")


def is_adapter_key(key: str) -> bool:
    """LoRA tensors plus the trainable heads; everything a LoRA-only checkpoint holds."""
    return is_lora_key(key) or key.startswith(ADAPTER_HEAD_PREFIXES)


def checkpoint_state_dict_keys(checkpoint_id: Path) -> Optional[set[str]]:
    """Keys stored in a torch.distributed.checkpoint directory, or None if unknown."""
    metadata_path = Path(checkpoint_id) / ".metadata"
    if not metadata_path.exists():
        return None
    try:
        with metadata_path.open("rb") as f:
            metadata = pickle.load(f)
    except Exception as exc:
        logger.warning("Could not read checkpoint metadata from %s: %s", metadata_path, exc)
        return None
    state_dict_metadata = getattr(metadata, "state_dict_metadata", None)
    if state_dict_metadata is None:
        return None
    return set(state_dict_metadata.keys())


def is_lora_only_checkpoint(checkpoint_id: Path) -> bool:
    """True if the checkpoint's metadata lists only LoRA tensors."""
    keys = checkpoint_state_dict_keys(checkpoint_id)
    return bool(keys) and all(".lora_" in key or key.startswith(ADAPTER_HEAD_PREFIXES) for key in keys)


def restrict_state_dict_to_checkpoint(
    model_state_dict: Dict[str, Any], checkpoint_id: Path
) -> Dict[str, Any]:
    """Drop keys the checkpoint does not contain.

    dist_ckpt.load raises ``Missing key in checkpoint state_dict: <fqn>`` for any
    entry in the target dict that the checkpoint lacks. get_model_state returns
    every parameter, so loading a checkpoint written with save_base_weights=false
    (LoRA tensors only, the frozen base being reloaded from the base model dir
    instead) dies on the first base tensor it reaches (e.g. embed.weight).

    The intersection is computed from the checkpoint's own .metadata, so it is
    identical on every rank and cannot desynchronise the load. Keys are only ever
    removed, never invented; an unexpectedly small intersection is refused rather
    than silently loading an almost-empty checkpoint.
    """
    checkpoint_keys = checkpoint_state_dict_keys(checkpoint_id)
    if checkpoint_keys is None:
        return model_state_dict
    kept = {key: value for key, value in model_state_dict.items() if key in checkpoint_keys}
    dropped = len(model_state_dict) - len(kept)
    if dropped == 0:
        return model_state_dict
    if not kept:
        raise ValueError(
            f"Checkpoint {checkpoint_id} shares no keys with the model state dict "
            f"({len(model_state_dict)} vs {len(checkpoint_keys)} checkpoint keys); "
            "refusing to load a disjoint checkpoint."
        )
    logger.info(
        "Checkpoint %s holds %d/%d model keys; loading only those "
        "(the rest come from the base checkpoint).",
        checkpoint_id,
        len(kept),
        len(model_state_dict),
    )
    return kept


def base_checkpoint_load_state_for_lora(
    model_state_dict: Dict[str, Any], checkpoint_id: Path
) -> Dict[str, Any]:
    """Map a LoRA model's state dict onto the keys of a plain (non-LoRA) base checkpoint.

    LoRA wraps each target as ``<name>.base_layer``; a base checkpoint stores it as
    ``<name>``. The returned dict aliases those keys (sharing the tensors) and omits
    the LoRA tensors, which the base checkpoint does not have. A checkpoint that
    already uses LoRA key names is loaded as is.
    """
    if not any(".base_layer." in key for key in model_state_dict):
        return model_state_dict
    checkpoint_keys = checkpoint_state_dict_keys(checkpoint_id)
    if checkpoint_keys is not None and any(".base_layer." in key or ".lora_" in key for key in checkpoint_keys):
        logger.info("Loading LoRA checkpoint into LoRA model without base-key aliasing.")
        return model_state_dict

    load_state_dict = {}
    aliased_base_keys = 0
    skipped_lora_keys = 0
    for key, value in model_state_dict.items():
        if is_adapter_key(key):
            skipped_lora_keys += 1
            continue
        load_key = key.replace(".base_layer.", ".")
        if load_key != key:
            aliased_base_keys += 1
        load_state_dict[load_key] = value

    logger.info(
        "Loading base checkpoint into LoRA model with %d aliased base keys and %d fresh LoRA keys.",
        aliased_base_keys,
        skipped_lora_keys,
    )
    return load_state_dict


def load_base_model_weights(
    model,
    base_model_dir: str,
    global_rank: int,
    fully_sharded_size: Optional[int] = None,
    dcp_for_optimizer: bool = True,
) -> Optional[Path]:
    """Load the frozen base weights from ``base_model_dir`` into ``model``.

    Returns the base optimizer path (None if the base has none) for the caller to
    use or ignore.
    """
    base_model_path, base_optim_path = get_base_model_checkpoint_path(
        base_model_dir, global_rank, fully_sharded_size, dcp_for_optimizer
    )
    logger.info(f"Reloading base model from {base_model_path} ...")
    hsdp_group = get_hybrid_shard_data_parallel_group()
    reloaded_model_state_dict = get_model_state(model, full_state=False)
    base_load_state_dict = base_checkpoint_load_state_for_lora(reloaded_model_state_dict, base_model_path)
    dist_ckpt.load(base_load_state_dict, checkpoint_id=base_model_path, process_group=hsdp_group)
    set_model_state(model, reloaded_model_state_dict, full_state=False)
    if base_load_state_dict is not reloaded_model_state_dict:
        del base_load_state_dict
    del reloaded_model_state_dict
    logger.info("Reloaded base model.")
    return base_optim_path


def load_partial_checkpoint_over_model(model, checkpoint_id: Path) -> int:
    """Load the keys ``checkpoint_id`` holds into ``model``; other keys keep their values.

    dist_ckpt.load rejects target keys the checkpoint lacks, while set_model_state
    rejects a dict missing model keys, so load through the intersected dict and
    merge it into the full state. Returns the number of tensors loaded.
    """
    hsdp_group = get_hybrid_shard_data_parallel_group()
    state_dict = get_model_state(model, full_state=False)
    load_state_dict = restrict_state_dict_to_checkpoint(state_dict, checkpoint_id)
    n_loaded = len(load_state_dict)
    dist_ckpt.load(load_state_dict, checkpoint_id=checkpoint_id, process_group=hsdp_group)
    state_dict.update(load_state_dict)
    del load_state_dict
    set_model_state(model, state_dict, full_state=False)
    return n_loaded
