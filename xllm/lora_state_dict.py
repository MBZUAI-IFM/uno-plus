"""LoRA-only sharded model state dict without unsharding the frozen base.

``get_model_state_dict(model, StateDictOptions(full_state_dict=False))`` on an
FSDP1 model runs FSDP's SHARDED_STATE_DICT hooks, which unshard (all-gather)
*every* FSDP unit, re-chunk every parameter into a ShardedTensor and (with
``cpu_offload``) copy each chunk to host. For a frozen-base LoRA run whose
checkpoint keeps only the ``.lora_`` tensors (``save_base_weights=false``),
almost all of that traffic and host copying is thrown away by the filter that
follows.

:func:`get_lora_sharded_model_state` produces the same ``{fqn: ShardedTensor}``
entries for the kept keys -- same FQNs, same chunking (FSDP's own
``_ext_chunk_tensor`` with the unit's rank, world size and process group), same
dtype and values -- but unshards only the FSDP units that own a kept
parameter, one unit at a time with ``recurse=False``. With
``model.lora_fsdp_nest_frozen=true`` the large frozen base weights live in
nested units holding no kept key, so they are never gathered. Without nesting
the layer units still hold their frozen weights and are gathered as before,
so the saving is mostly the host offload and the skipped frozen-only units.

The result is a drop-in replacement for
``_lora_only_state_for_save(get_model_state(model, full_state=False))`` and is
written by DCP into the same checkpoint layout, so resume is unaffected.
"""
from typing import Any, Callable, Dict, List, Optional

import torch
from torch import nn


def _default_keep(fqn: str) -> bool:
    from xllm.lora_checkpoint import is_adapter_key

    return is_adapter_key(fqn)


def _clean_fqn(name: str) -> str:
    # The prefixes FSDP / activation checkpointing / torch.compile insert into
    # module paths; FQN-based state dicts strip exactly these.
    for token in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod."):
        name = name.replace(token, "")
    return name


@torch.no_grad()
def get_lora_sharded_model_state(
    model: nn.Module,
    keep: Optional[Callable[[str], bool]] = None,
    cpu_offload: bool = True,
) -> Dict[str, Any]:
    """Sharded state dict restricted to parameters whose FQN satisfies ``keep``.

    Must be called on every rank, with the model idle (between steps): it
    issues one all-gather per FSDP unit that owns a kept parameter, in the
    deterministic ``FSDP.fsdp_modules`` order.

    Returns ``None`` when the model has no FSDP unit owning a kept parameter, so
    the caller can fall back to the generic path.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._fsdp_extensions import _ext_chunk_tensor

    keep = keep or _default_keep
    clean_name = {id(p): _clean_fqn(n) for n, p in model.named_parameters(remove_duplicate=False)}

    state: Dict[str, Any] = {}
    units: List[FSDP] = FSDP.fsdp_modules(model)
    if not units:
        return None
    for unit in units:
        handle = getattr(unit, "_handle", None)
        if handle is None or not handle._use_orig_params:
            if handle is not None:
                raise RuntimeError("get_lora_sharded_model_state requires use_orig_params=True")
            continue
        if not handle.uses_sharded_strategy:
            raise RuntimeError("get_lora_sharded_model_state requires a sharded FSDP strategy")
        wanted = [
            (clean_name[id(p)], p)
            for p in handle.flat_param._params
            if id(p) in clean_name and keep(clean_name[id(p)])
        ]
        if not wanted:
            continue
        with FSDP.summon_full_params(unit, recurse=False, writeback=False, offload_to_cpu=False):
            for fqn, param in wanted:
                sharded = _ext_chunk_tensor(
                    tensor=param.detach(),
                    rank=unit.rank,
                    world_size=unit.world_size,
                    num_devices_per_node=unit._device_handle.device_count(),
                    pg=unit.process_group,
                    fsdp_extension=unit._fsdp_extension,
                )
                if cpu_offload:
                    sharded = sharded.cpu()
                state[fqn] = sharded
    if not state:
        return None
    # Same key order as the generic path (model.state_dict order).
    order = {_clean_fqn(n): i for i, (n, _) in enumerate(model.named_parameters(remove_duplicate=False))}
    return dict(sorted(state.items(), key=lambda kv: order.get(kv[0], len(order))))
