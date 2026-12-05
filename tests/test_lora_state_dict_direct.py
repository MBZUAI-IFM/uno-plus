"""xllm.lora_state_dict.get_lora_sharded_model_state == filtered generic sharded state dict."""

import functools
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _describe(sharded):
    meta = sharded.metadata()
    shards = sorted(
        (tuple(m.shard_offsets), tuple(m.shard_sizes), str(m.placement)) for m in meta.shards_metadata
    )
    local = [(tuple(s.metadata.shard_offsets), s.tensor.detach().clone()) for s in sharded.local_shards()]
    return tuple(meta.size), meta.tensor_properties.dtype, shards, local


def _worker(rank, world_size, port, nest, out_dir):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        from test_lora_fsdp_nest_frozen import _tiny_mova_layer
        from xllm.lora_state_dict import get_lora_sharded_model_state
        from xllm.models.transformer import wrap_frozen_submodules

        fsdp = functools.partial(FSDP, use_orig_params=True, device_id=torch.device("cpu"))
        layers = []
        for _ in range(2):
            layer = _tiny_mova_layer()
            with torch.no_grad():  # non-trivial LoRA values (lora_b starts at zero)
                for name, param in layer.named_parameters():
                    if ".lora_" in name:
                        param.normal_(0.0, 0.5)
            if nest:
                assert wrap_frozen_submodules(layer, min_numel=0, wrap_fn=fsdp)
            layers.append(fsdp(layer))
        model = fsdp(nn.ModuleDict({"layers": nn.ModuleList(layers)}))

        generic = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
        )
        generic = {k: v for k, v in generic.items() if ".lora_" in k or ".lora_dropout" in k}
        direct = get_lora_sharded_model_state(model)
        assert direct is not None
        assert list(direct) == list(generic), (list(direct)[:5], list(generic)[:5])
        for key in generic:
            g_size, g_dtype, g_shards, g_local = _describe(generic[key])
            d_size, d_dtype, d_shards, d_local = _describe(direct[key])
            assert (g_size, g_dtype, g_shards) == (d_size, d_dtype, d_shards), key
            assert len(g_local) == len(d_local), key
            for (go, gt), (do, dt) in zip(g_local, d_local):
                assert go == do and torch.equal(gt, dt), key
            assert all(s.tensor.device.type == "cpu" for s in direct[key].local_shards())

        # Round trip through DCP: a direct save loads back via the generic path.
        import torch.distributed.checkpoint as dcp

        path = os.path.join(out_dir, f"nest{int(nest)}")
        dcp.save(direct, checkpoint_id=path)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if ".lora_" in name:
                    param.zero_()
        reload = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
        )
        reload = {k: v for k, v in reload.items() if ".lora_" in k}
        dcp.load(reload, checkpoint_id=path)
        for key in generic:
            for a, b in zip(generic[key].local_shards(), reload[key].local_shards()):
                assert torch.equal(a.tensor, b.tensor), key
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("nest", [False, True])
def test_direct_lora_state_matches_generic(tmp_path, nest):
    if dist.is_initialized():
        pytest.skip("process group already initialised")
    world_size = 2
    mp.spawn(_worker, args=(world_size, _free_port(), nest, str(tmp_path)), nprocs=world_size, join=True)
