from typing import Optional

import torch
from torch import nn
from torch.distributed.fsdp.wrap import enable_wrap, wrap
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

from xllm.distributed import FullyShardedDataParallel
from xllm.config import ModelConf
from xllm.distributed import (
    get_context_parallel_world_size,
    get_data_parallel_world_size,
    get_model_parallel_group,
    get_model_parallel_world_size,
)
from xllm.distributed.utils import get_device_mesh
from xllm.utils import (
    get_torch_dtype,
    create_on_gpu,
)
from xllm.data.tokenizer import Tokenizer
from xllm.models.xllm import XLLModel
from xllm.models.transformer import Transformer


def get_model_cls(arch: str):
    return {
        "transformer": Transformer,
    }[arch]


def build_model(
    model_cfg: ModelConf,
    dtype: str,
    fully_sharded_size: Optional[int],
    fp32_reduce_scatter: bool,
    reshard_after_forward: bool,
    forward_prefetch: bool,
    tokenizer: Tokenizer,
) -> nn.Module:
    data_parallel_size = get_data_parallel_world_size()
    context_parallel_size = get_context_parallel_world_size()
    fully_sharded_size = data_parallel_size if fully_sharded_size is None else fully_sharded_size
    assert data_parallel_size % fully_sharded_size == 0
    assert fully_sharded_size > 1 or context_parallel_size == 1

    replicated_size = data_parallel_size // fully_sharded_size * context_parallel_size
    if replicated_size == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD if reshard_after_forward else ShardingStrategy.SHARD_GRAD_OP
    else:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD if reshard_after_forward else ShardingStrategy._HYBRID_SHARD_ZERO2

    device_mesh = get_device_mesh(fully_sharded_size, replicated_size, get_model_parallel_world_size())
    compute_dtype = get_torch_dtype(dtype)
    assert compute_dtype is not None, f"Unknown dtype: {dtype}"
    mixed_precision = MixedPrecision(param_dtype=compute_dtype,
                                     reduce_dtype=torch.float32 if fp32_reduce_scatter else compute_dtype,
                                     buffer_dtype=torch.float32)
    fsdp_cfg = {
        "model_parallel_process_group": get_model_parallel_group(),
        "sharding_strategy": sharding_strategy,
        "mixed_precision": mixed_precision,
        "forward_prefetch": forward_prefetch,
        "sync_module_states": False,
        # Always True, not derived from lora_rank: a LoRA-off base control
        # (lora_rank=0) must be built exactly like the LoRA run it is compared
        # against, differing only in the adapter. With use_orig_params=False it
        # would be the only configuration built with flat parameters, a path
        # the training, eval and checkpoint-reload code is not exercised on.
        # FSDP1's state_dict hooks re-register the original parameters, so
        # model state-dict keys match either way, and True costs nothing: the
        # unit keeps one flat parameter and the originals are views into it.
        # A LoRA-off full finetune now sees per-original-parameter views in the
        # optimizer instead of flat parameters.
        "use_orig_params": True,
        "device_mesh": device_mesh,
        "device_id": torch.cuda.current_device()
    }
    model_cls = get_model_cls(model_cfg.arch)
    with create_on_gpu():
        with enable_wrap(wrapper_cls=FullyShardedDataParallel, **fsdp_cfg):
            model = model_cls(model_cfg, tokenizer)
            model = wrap(model.cuda())
            model.train()

        return model


def init_cache(model: FullyShardedDataParallel):
    if isinstance(model.module, Transformer):
        return init_transformer_cache(model)
    else:
        raise ValueError(f"Unknown model type: {type(model)}")


def init_transformer_cache(model):
    cache = [(None, None, 0) for _ in range(model.num_layers)]
    return cache


def truncate_cache(cache, truncated_cache):
    cache_layers, cache_output = cache
    truncated_layers, truncated_output = truncated_cache
    n_layers = len(cache_layers)
    for i in range(n_layers):
        cache_attn, cache_norm, hx = cache_layers[i]
        cache_layers[i] = (cache_attn, truncated_layers[i][1], hx)

    cache = (cache_layers, truncated_output)
    return cache
