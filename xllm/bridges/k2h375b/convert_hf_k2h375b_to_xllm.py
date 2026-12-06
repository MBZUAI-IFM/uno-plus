#!/usr/bin/env python3
"""Convert IFM/K2-Horizon-375B-A23B (HF safetensors) to a TP-sharded xLLM base checkpoint.

The output has the same layout as ``xllm/bridges/mova/convert_hf_mova_to_xllm.py`` writes for
MoVA-36B, so the trainer loads it through the same ``--base_model_dir`` path:

    <output>/full_model.tp00 ... full_model.tp{N-1}   (DCP, FP32, one per TP rank)
    <output>/config.json, conversion_manifest.json, READY

K2-Horizon-375B is a plain (non-MoVA) K2 MoE: 61 layers, the first 3 dense, the
rest 192 routed experts (top-8, sigmoid + choice bias, scale 2.5) plus 1 shared
expert, GQA 48/8 with head_dim 128, partial RoPE on 64 of the 128 head dims,
no attention gate, no q/k norm. It maps to the xLLM preset ``k2moe-375B-a23B``
(``TransformerBlock`` for the dense prefix, ``TransformerMoEBlock`` after it).

Weight-layout notes (each one is checked by tests/test_k2h375b_convert.py):

* q/k: the HF export stores every head in "split halves" order and the HF
  attention converts back to xLLM's interleaved order before applying RoPE to
  the first ``rope_head_dim`` interleaved dims (``split_to_interleaved`` in
  modeling_k2_horizon.py). So the inverse permutation is over the WHOLE head,
  exactly as for full RoPE.
* norms: xLLM stores ``gain - 1`` (see ``native_norm``).
* routed experts are partitioned over the TP group (xLLM runs expert
  parallelism on the model-parallel group); everything else is split exactly as
  in the MoVA converter's dense/shared-expert paths.

Large-model usage (one TP partition per process, e.g. a Slurm array, then a
finalize step):

    python xllm/bridges/k2h375b/convert_hf_k2h375b_to_xllm.py --hf-dir HF --output-dir OUT --tp-size 8 --tp-rank $R
    python xllm/bridges/k2h375b/convert_hf_k2h375b_to_xllm.py --hf-dir HF --output-dir OUT --tp-size 8 --finalize

Without ``--tp-rank``/``--finalize`` every partition is converted in turn and
the directory is finalized in one run.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Callable, Dict, Iterable, NamedTuple, Optional

import torch
import torch.distributed.checkpoint as dist_ckpt
from safetensors import safe_open


# The released IFM/K2-Horizon-375B-A23B. ``validate_source`` refuses anything
# else unless called with expected=None (the tiny round-trip tests do that).
EXPECTED = {
    "hidden_size": 6144,
    "num_hidden_layers": 61,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_head_dim": 64,
    "num_dense_layers": 3,
    "intermediate_size": 16384,
    "moe_intermediate_size": 1792,
    "num_experts": 192,
    "num_experts_per_tok": 8,
    "num_shared_experts": 1,
    "layernorm_num_groups": 1,
    "vocab_size": 250624,
    "rope_theta": 10_000_000.0,
    "router_score_func": "sigmoid",
    "router_scaling_factor": 2.5,
}

INDEX_FILENAME = "model.safetensors.index.json"
GLOBAL_KEYS = ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_clone(tensor: torch.Tensor, dim: int, rank: int, size: int) -> torch.Tensor:
    if tensor.shape[dim] % size:
        raise ValueError(
            f"Cannot split shape {tuple(tensor.shape)} on dim {dim} over {size} ranks"
        )
    return tensor.chunk(size, dim=dim)[rank].contiguous()


def unpermute_qk(weight: torch.Tensor, heads: int) -> torch.Tensor:
    """Inverse of xllm_bridges/huggingface/xllm_to_hf_main.py:permute_qk (whole head)."""
    rows, columns = weight.shape
    if rows % (2 * heads):
        raise ValueError(f"Invalid q/k shape {tuple(weight.shape)} for {heads} heads")
    return (
        weight.reshape(heads, 2, rows // heads // 2, columns)
        .transpose(1, 2)
        .reshape(rows, columns)
    )


def native_norm(weight: torch.Tensor) -> torch.Tensor:
    """HF norm gain -> xLLM ``gain - 1`` storage (xLLM norms add 1.0 back in forward)."""
    return weight - 1.0


def canonical_config(raw: dict) -> dict:
    """Read the HF config into xLLM-style field names and refuse unsupported features."""
    config = dict(raw)
    dense = sorted(int(index) for index in (raw.get("mlp_only_layers") or []))
    if dense != list(range(len(dense))):
        raise ValueError(
            f"mlp_only_layers={raw.get('mlp_only_layers')} is not a contiguous leading "
            "range; xLLM selects dense layers with layer < num_dense_layers"
        )
    config["num_dense_layers"] = len(dense)
    rope_parameters = raw.get("rope_parameters") or {}
    if raw.get("rope_theta") is not None:
        config["rope_theta"] = float(raw["rope_theta"])
    elif "rope_theta" in rope_parameters:
        config["rope_theta"] = float(rope_parameters["rope_theta"])
    else:
        raise ValueError("HF config has neither rope_theta nor rope_parameters.rope_theta")
    rope_type = rope_parameters.get("rope_type", "default")
    if rope_type != "default" or raw.get("rope_scaling"):
        raise ValueError(f"Only default RoPE is supported, got {rope_parameters or raw.get('rope_scaling')}")
    if config.get("head_dim") is None:
        config["head_dim"] = raw["hidden_size"] // raw["num_attention_heads"]
    if config.get("rope_head_dim") is None:
        config["rope_head_dim"] = config["head_dim"]

    unsupported = []
    if int(raw.get("mova_num_experts") or 0) != 0:
        unsupported.append("mova_num_experts != 0 (use xllm/bridges/mova/convert_hf_mova_to_xllm.py)")
    if raw.get("attention_gate_func") is not None:
        unsupported.append(f"attention_gate_func={raw['attention_gate_func']!r}")
    if raw.get("query_key_norm"):
        unsupported.append("query_key_norm=true")
    if raw.get("sliding_window") is not None or raw.get("use_sliding_window"):
        unsupported.append("sliding window attention")
    if raw.get("attention_bias"):
        unsupported.append("attention_bias=true")
    if raw.get("tie_word_embeddings"):
        unsupported.append("tie_word_embeddings=true")
    if not raw.get("norm_topk_prob", True):
        unsupported.append("norm_topk_prob=false (xLLM TopKRouter always renormalizes top-k)")
    if int(raw.get("decoder_sparse_step", 1)) != 1:
        unsupported.append(f"decoder_sparse_step={raw['decoder_sparse_step']}")
    if raw.get("hidden_act", "silu") != "silu":
        unsupported.append(f"hidden_act={raw['hidden_act']!r}")
    if raw.get("router_score_func") not in ("sigmoid", "softmax"):
        unsupported.append(f"router_score_func={raw.get('router_score_func')!r}")
    if unsupported:
        raise ValueError("Unsupported K2-Horizon features: " + "; ".join(unsupported))
    config["moe_gate_bias"] = bool(raw.get("moe_gate_bias", False))
    config["router_scaling_factor"] = float(raw.get("router_scaling_factor") or 1.0)
    return config


def expected_layer_keys(layer: int, sparse: bool, cfg: dict) -> set[str]:
    prefix = f"model.layers.{layer}"
    keys = {
        f"{prefix}.self_attn.q_proj.weight",
        f"{prefix}.self_attn.k_proj.weight",
        f"{prefix}.self_attn.v_proj.weight",
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.post_attention_layernorm.weight",
    }
    if not sparse:
        return keys | {
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
        }
    keys.add(f"{prefix}.mlp.gate.weight")
    if cfg["moe_gate_bias"]:
        keys.add(f"{prefix}.mlp.gate.bias")
    if cfg["num_shared_experts"] > 0:
        keys |= {
            f"{prefix}.mlp.shared_experts.gate_proj.weight",
            f"{prefix}.mlp.shared_experts.down_proj.weight",
            f"{prefix}.mlp.shared_experts.up_proj.weight",
        }
    for expert in range(cfg["num_experts"]):
        keys |= {
            f"{prefix}.mlp.experts.{expert}.gate_proj.weight",
            f"{prefix}.mlp.experts.{expert}.down_proj.weight",
            f"{prefix}.mlp.experts.{expert}.up_proj.weight",
        }
    return keys


class Source(NamedTuple):
    config: dict
    weight_map: Dict[str, str]
    index_path: Path


def validate_source(hf_dir: Path, expected: Optional[dict] = EXPECTED) -> Source:
    config = canonical_config(json.loads((hf_dir / "config.json").read_text()))
    for key, value in (expected or {}).items():
        actual = config.get(key)
        if isinstance(value, float):
            ok = actual is not None and float(actual) == value
        else:
            ok = actual == value
        if not ok:
            raise ValueError(f"HF config {key}={actual!r}, expected {value!r}")
    index_path = hf_dir / INDEX_FILENAME
    weight_map = json.loads(index_path.read_text())["weight_map"]
    wanted = set(GLOBAL_KEYS)
    for layer in range(config["num_hidden_layers"]):
        wanted |= expected_layer_keys(layer, layer >= config["num_dense_layers"], config)
    actual = set(weight_map)
    if actual != wanted:
        raise ValueError(
            "HF key coverage mismatch: "
            f"missing={sorted(wanted - actual)[:20]}, extra={sorted(actual - wanted)[:20]}"
        )
    missing_files = sorted({f for f in weight_map.values() if not (hf_dir / f).is_file()})
    if missing_files:
        raise FileNotFoundError(f"Missing HF shards: {missing_files[:5]}")
    return Source(config, weight_map, index_path)


class ShardReader:
    """Lazy FP32 reads by key; keeps one safetensors handle per shard open."""

    def __init__(self, hf_dir: Path, weight_map: Dict[str, str]):
        self.hf_dir = hf_dir
        self.weight_map = weight_map
        self.handles = {}
        self.bytes_read = 0

    def __call__(self, key: str) -> torch.Tensor:
        filename = self.weight_map[key]
        handle = self.handles.get(filename)
        if handle is None:
            handle = safe_open(str(self.hf_dir / filename), framework="pt", device="cpu")
            self.handles[filename] = handle
        tensor = handle.get_tensor(key)
        self.bytes_read += tensor.numel() * tensor.element_size()
        # BF16 -> FP32 is exact; xLLM builds FP32 parameters and casts to the
        # compute dtype through FSDP mixed precision.
        return tensor if tensor.dtype == torch.float32 else tensor.float()

    def close_except(self, keep: Iterable[str] = ()) -> None:
        keep = set(keep)
        for filename in list(self.handles):
            if filename not in keep:
                del self.handles[filename]


Getter = Callable[[str], torch.Tensor]


def convert_layer(get: Getter, layer: int, rank: int, tp_size: int, cfg: dict) -> Dict[str, torch.Tensor]:
    hf = f"model.layers.{layer}"
    native = f"layers.{layer}"
    sparse = layer >= cfg["num_dense_layers"]
    split = lambda key, dim: split_clone(get(key), dim, rank, tp_size)

    result = {
        f"{native}.norm.weight": native_norm(split(f"{hf}.input_layernorm.weight", 0)),
        f"{native}.attention.wq.weight": split_clone(
            unpermute_qk(get(f"{hf}.self_attn.q_proj.weight"), cfg["num_attention_heads"]),
            0, rank, tp_size,
        ),
        f"{native}.attention.wk.weight": split_clone(
            unpermute_qk(get(f"{hf}.self_attn.k_proj.weight"), cfg["num_key_value_heads"]),
            0, rank, tp_size,
        ),
        f"{native}.attention.wv.weight": split(f"{hf}.self_attn.v_proj.weight", 0),
        f"{native}.attention.wo.weight": split(f"{hf}.self_attn.o_proj.weight", 1),
    }
    if not sparse:
        result.update({
            f"{native}.nffn.norm.weight": native_norm(split(f"{hf}.post_attention_layernorm.weight", 0)),
            f"{native}.nffn.fc1.weight": split(f"{hf}.mlp.gate_proj.weight", 0),
            f"{native}.nffn.fc2.weight": split(f"{hf}.mlp.down_proj.weight", 1),
            f"{native}.nffn.fc3.weight": split(f"{hf}.mlp.up_proj.weight", 0),
        })
        return result

    result[f"{native}.moe.norm.weight"] = native_norm(split(f"{hf}.post_attention_layernorm.weight", 0))
    result[f"{native}.moe.router.weight"] = split(f"{hf}.mlp.gate.weight", 1)
    if cfg["moe_gate_bias"]:
        result[f"{native}.moe.router.bias"] = get(f"{hf}.mlp.gate.bias").clone()
    num_experts = cfg["num_experts"]
    if num_experts % tp_size:
        raise ValueError(f"num_experts={num_experts} is not divisible by tp_size={tp_size}")
    first, last = rank * num_experts // tp_size, (rank + 1) * num_experts // tp_size
    for native_name, hf_name in (("weight1", "gate_proj"), ("weight2", "down_proj"), ("weight3", "up_proj")):
        result[f"{native}.moe.experts.{native_name}"] = torch.stack(
            [get(f"{hf}.mlp.experts.{e}.{hf_name}.weight") for e in range(first, last)], dim=0
        ).contiguous()
    if cfg["num_shared_experts"] > 0:
        result[f"{native}.moe.fc1.weight"] = split(f"{hf}.mlp.shared_experts.gate_proj.weight", 1)
        result[f"{native}.moe.fc2.weight"] = split(f"{hf}.mlp.shared_experts.down_proj.weight", 0)
        result[f"{native}.moe.fc3.weight"] = split(f"{hf}.mlp.shared_experts.up_proj.weight", 1)
    return result


def output_weights(get: Getter, rank: int, tp_size: int) -> Dict[str, torch.Tensor]:
    return {
        "embed.weight": split_clone(get("model.embed_tokens.weight"), 1, rank, tp_size),
        "output.final_norm.weight": native_norm(split_clone(get("model.norm.weight"), 0, rank, tp_size)),
        "output.output.weight": split_clone(get("lm_head.weight"), 0, rank, tp_size),
    }


def convert_partition(get: Getter, cfg: dict, rank: int, tp_size: int, log=print) -> Dict[str, torch.Tensor]:
    native: Dict[str, torch.Tensor] = {}
    for layer in range(cfg["num_hidden_layers"]):
        native.update(convert_layer(get, layer, rank, tp_size, cfg))
        if log is not None:
            log(f"tp={rank} converted layer={layer}")
    native.update(output_weights(get, rank, tp_size))
    validate_shapes(native, cfg, tp_size)
    return native


def expected_native_shapes(cfg: dict, tp_size: int) -> Dict[str, tuple]:
    d, hd = cfg["hidden_size"], cfg["head_dim"]
    nq, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    t = tp_size
    shapes = {
        "embed.weight": (cfg["vocab_size"], d // t),
        "output.final_norm.weight": (d // t,),
        "output.output.weight": (cfg["vocab_size"] // t, d),
    }
    for layer in range(cfg["num_hidden_layers"]):
        p = f"layers.{layer}"
        shapes.update({
            f"{p}.norm.weight": (d // t,),
            f"{p}.attention.wq.weight": (nq * hd // t, d),
            f"{p}.attention.wk.weight": (nkv * hd // t, d),
            f"{p}.attention.wv.weight": (nkv * hd // t, d),
            f"{p}.attention.wo.weight": (d, nq * hd // t),
        })
        if layer < cfg["num_dense_layers"]:
            f = cfg["intermediate_size"]
            shapes.update({
                f"{p}.nffn.norm.weight": (d // t,),
                f"{p}.nffn.fc1.weight": (f // t, d),
                f"{p}.nffn.fc2.weight": (d, f // t),
                f"{p}.nffn.fc3.weight": (f // t, d),
            })
            continue
        e, m = cfg["num_experts"], cfg["moe_intermediate_size"]
        shapes.update({
            f"{p}.moe.norm.weight": (d // t,),
            f"{p}.moe.router.weight": (e, d // t),
            f"{p}.moe.experts.weight1": (e // t, m, d),
            f"{p}.moe.experts.weight2": (e // t, d, m),
            f"{p}.moe.experts.weight3": (e // t, m, d),
        })
        if cfg["moe_gate_bias"]:
            shapes[f"{p}.moe.router.bias"] = (e,)
        if cfg["num_shared_experts"] > 0:
            s = m * cfg["num_shared_experts"]
            shapes.update({
                f"{p}.moe.fc1.weight": (s, d // t),
                f"{p}.moe.fc2.weight": (d // t, s),
                f"{p}.moe.fc3.weight": (s, d // t),
            })
    return shapes


def validate_shapes(state: Dict[str, torch.Tensor], cfg: dict, tp_size: int) -> None:
    expected = expected_native_shapes(cfg, tp_size)
    if set(state) != set(expected):
        raise ValueError(
            f"Native key mismatch: missing={sorted(set(expected) - set(state))[:10]}, "
            f"extra={sorted(set(state) - set(expected))[:10]}"
        )
    bad = [(k, tuple(v.shape), expected[k]) for k, v in state.items() if tuple(v.shape) != expected[k]]
    if bad:
        raise ValueError(f"Native shape mismatch (key, got, expected): {bad[:10]}")
    if any(tensor.dtype != torch.float32 for tensor in state.values()):
        raise ValueError("The base checkpoint must be FP32 on disk")


def native_config(cfg: dict, source: Path, tp_size: int) -> dict:
    return {
        "schema_version": 1,
        "artifact_type": "xllm-model-only-base",
        "xllm_model_preset": "k2moe-375B-a23B",
        "source_hf_dir": str(source),
        "model_parallel_size": tp_size,
        "model": {
            "model_dim": cfg["hidden_size"],
            "num_layers": cfg["num_hidden_layers"],
            "num_dense_layers": cfg["num_dense_layers"],
            "num_heads": cfg["num_attention_heads"],
            "num_kv_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"],
            "rope_head_dim": cfg["rope_head_dim"],
            "rope_base": int(cfg["rope_theta"]),
            "vocab_size": cfg["vocab_size"],
            "ffn_hidden_dim": cfg["intermediate_size"],
            "expert_inter_dim": cfg["moe_intermediate_size"],
            "num_experts": cfg["num_experts"],
            "num_activated_experts": cfg["num_experts_per_tok"],
            "num_shared_experts": cfg["num_shared_experts"],
            "num_values": 0,
            "moe_router_score_func": cfg["router_score_func"],
            "moe_router_bias": cfg["moe_gate_bias"],
            "moe_router_scaling_factor": cfg["router_scaling_factor"],
            "layernorm_num_groups": cfg.get("layernorm_num_groups", 1),
            "norm_eps": cfg.get("rms_norm_eps", 1e-6),
            "apply_attn_gate": False,
            "qknorm": False,
        },
    }


def staging_dir(output_dir: Path) -> Path:
    # Deterministic so independent per-rank processes (a Slurm array) share it.
    return output_dir.with_name(f".{output_dir.name}.incomplete")


def partition_dir(root: Path, rank: int) -> Path:
    return root / f"full_model.tp{rank:02d}"


def convert_one_partition(hf_dir: Path, source: Source, output_dir: Path, rank: int, tp_size: int) -> dict:
    stage = staging_dir(output_dir)
    stage.mkdir(parents=True, exist_ok=True)
    final = partition_dir(stage, rank)
    summary_path = stage / f"partition.tp{rank:02d}.json"
    if final.exists() and summary_path.exists():
        print(f"tp={rank} already converted, skipping", flush=True)
        return json.loads(summary_path.read_text())
    temporary = stage / f".full_model.tp{rank:02d}.partial-{os.getpid()}"
    started = time.time()
    reader = ShardReader(hf_dir, source.weight_map)
    native = convert_partition(reader, source.config, rank, tp_size, log=lambda m: print(m, flush=True))
    reader.close_except()
    numel = sum(tensor.numel() for tensor in native.values())
    dist_ckpt.save(native, checkpoint_id=temporary, no_dist=True)
    metadata = dist_ckpt.FileSystemReader(temporary).read_metadata()
    if set(metadata.state_dict_metadata) != set(native):
        raise ValueError(f"DCP metadata key mismatch for tp={rank}")
    summary = {
        "tp_rank": rank,
        "tensor_count": len(native),
        "numel": numel,
        "bytes_read": reader.bytes_read,
        "elapsed_seconds": time.time() - started,
    }
    del native, metadata
    gc.collect()
    if final.exists():
        shutil.rmtree(final)
    temporary.rename(final)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"tp={rank} saved tensors={summary['tensor_count']} numel={numel}", flush=True)
    return summary


def finalize(hf_dir: Path, source: Source, output_dir: Path, tp_size: int) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    stage = staging_dir(output_dir)
    summaries = []
    expected_keys = set(expected_native_shapes(source.config, tp_size))
    for rank in range(tp_size):
        part = partition_dir(stage, rank)
        summary_path = stage / f"partition.tp{rank:02d}.json"
        if not part.exists() or not summary_path.exists():
            raise FileNotFoundError(f"Partition tp={rank} is missing under {stage}")
        keys = set(dist_ckpt.FileSystemReader(part).read_metadata().state_dict_metadata)
        if keys != expected_keys:
            raise ValueError(f"Partition tp={rank} has the wrong key set")
        summaries.append(json.loads(summary_path.read_text()))
        summary_path.unlink()
    (stage / "config.json").write_text(
        json.dumps(native_config(source.config, hf_dir, tp_size), indent=2, sort_keys=True) + "\n"
    )
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "converter": "xllm/bridges/k2h375b/convert_hf_k2h375b_to_xllm.py",
        "source_hf_dir": str(hf_dir),
        "source_config_sha256": sha256(hf_dir / "config.json"),
        "source_index_sha256": sha256(source.index_path),
        "tp_size": tp_size,
        "partitions": summaries,
    }
    (stage / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (stage / "READY").write_text("COMPLETE\n")
    stage.rename(output_dir)
    print(f"CONVERSION_COMPLETE output={output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tp-rank", type=int, default=None, help="convert only this partition")
    parser.add_argument("--finalize", action="store_true", help="check all partitions and mark READY")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--any-shape", action="store_true",
        help="skip the K2-Horizon-375B size check (tiny test models)",
    )
    args = parser.parse_args()
    hf_dir, output_dir = args.hf_dir.resolve(), args.output_dir.resolve()
    source = validate_source(hf_dir, expected=None if args.any_shape else EXPECTED)
    cfg = source.config
    for name, value in (
        ("num_attention_heads", cfg["num_attention_heads"]),
        ("num_key_value_heads", cfg["num_key_value_heads"]),
        ("num_experts", cfg["num_experts"]),
        ("vocab_size", cfg["vocab_size"]),
        ("hidden_size", cfg["hidden_size"]),
    ):
        if value % args.tp_size:
            raise ValueError(f"{name}={value} is not divisible by tp_size={args.tp_size}")
    print(f"SOURCE_VALID keys={len(source.weight_map)} tp_size={args.tp_size}", flush=True)
    if args.validate_only:
        return
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if args.tp_rank is not None:
        if not 0 <= args.tp_rank < args.tp_size:
            raise ValueError("--tp-rank out of range")
        convert_one_partition(hf_dir, source, output_dir, args.tp_rank, args.tp_size)
        return
    if not args.finalize:
        for rank in range(args.tp_size):
            convert_one_partition(hf_dir, source, output_dir, rank, args.tp_size)
    finalize(hf_dir, source, output_dir, args.tp_size)


if __name__ == "__main__":
    main()
