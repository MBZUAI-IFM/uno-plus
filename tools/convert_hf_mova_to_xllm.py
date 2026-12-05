#!/usr/bin/env python3
"""Convert the K2-Horizon MoVA-36B HF artifact to a TP-sharded (default TP2, --tp-size) xLLM checkpoint.

Two HF spellings are accepted for the same model:

* the author's LOCAL custom artifact (a ``pytorch_model.bin`` tree whose config
  uses the xLLM field names ``num_dense_layers`` / ``num_values`` /
  ``num_values_per_tok`` / top-level ``rope_theta`` and names the attention gate
  projection ``attn_gate_proj``), and
* the PUBLIC ``IFM/K2-Horizon-MoVA-36B-A4B`` release (safetensors whose config
  uses ``mlp_only_layers`` / ``mova_num_experts`` /
  ``mova_num_experts_per_tok`` / ``rope_parameters.rope_theta`` and names the
  same projection ``gate_proj``).

``canonical_config`` folds either schema into one dict of xLLM field names, and
``validate_source`` records which spelling each field came from so the emitted
``conversion_manifest.json`` says exactly what was read.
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
from typing import NamedTuple

import torch
import torch.distributed.checkpoint as dist_ckpt
from safetensors.torch import load_file


EXPECTED = {
    "hidden_size": 2560,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "num_dense_layers": 3,
    "num_experts": 100,
    "num_experts_per_tok": 8,
    "num_shared_experts": 1,
    "num_values": 64,
    "num_values_per_tok": 4,
    "head_dim": 128,
    "vocab_size": 250624,
}

# Preference order; the first file that exists wins.
INDEX_FILENAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# `model.layers.N.self_attn.<name>.weight`; the public release dropped the
# redundant `attn_` prefix that the local artifact kept.
ATTN_GATE_WEIGHT_NAMES = ("attn_gate_proj", "gate_proj")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Tensor-parallel width of the output checkpoint (--tp-size). Checkpoints are TP-specific:
# a run with --model_parallel_size N needs a base converted with --tp-size N.
TP_SIZE = 2


def split_clone(
    tensor: torch.Tensor, dim: int, rank: int, size: int | None = None
) -> torch.Tensor:
    size = TP_SIZE if size is None else size
    if tensor.shape[dim] % size:
        raise ValueError(
            f"Cannot split shape {tuple(tensor.shape)} on dim {dim} over {size} ranks"
        )
    return tensor.chunk(size, dim=dim)[rank].contiguous()


def unpermute_qk(weight: torch.Tensor, heads: int) -> torch.Tensor:
    rows, columns = weight.shape
    if rows % (2 * heads):
        raise ValueError(f"Invalid q/k shape {tuple(weight.shape)} for {heads} heads")
    return (
        weight.reshape(heads, 2, rows // heads // 2, columns)
        .transpose(1, 2)
        .reshape(rows, columns)
    )


def native_norm(weight: torch.Tensor) -> torch.Tensor:
    """Bias an HF norm gain into xLLM's (gain - 1) storage convention.

    Every xLLM norm adds 1.0 back in forward -- ``self.weight + 1.0`` in
    GroupRMSNorm/GroupLayerNorm and in the ``layer_or_rmsnorm_*`` fused kernels
    under xllm/models/fused_blocks/utils.py -- and both bridge converters shift
    accordingly (xllm_bridges/huggingface/hf_to_xllm_main.py subtracts 1.0,
    xllm_to_hf_main.py adds it). Copying the HF gain verbatim would scale every
    residual by roughly 2x.
    """
    return weight - 1.0


def canonical_config(raw: dict) -> tuple[dict, dict]:
    """Fold either HF schema into one dict keyed by the canonical xLLM names.

    Returns ``(config, schema)`` where ``schema`` maps each canonical field that
    had to be translated to the spelling actually found in the artifact, so the
    conversion is auditable after the fact.
    """
    config = dict(raw)
    schema: dict[str, str] = {}

    if raw.get("num_dense_layers") is not None:
        config["num_dense_layers"] = int(raw["num_dense_layers"])
    elif raw.get("mlp_only_layers") is not None:
        # The public release lists the dense layer indices instead of a count.
        dense = sorted(int(index) for index in raw["mlp_only_layers"])
        config["num_dense_layers"] = len(dense)
        schema["num_dense_layers"] = "mlp_only_layers"
        # Everything downstream decides dense vs sparse with `layer >=
        # num_dense_layers`, i.e. a dense *prefix*. A non-contiguous list (or one
        # that does not start at 0) would silently produce a wrong mapping, so
        # refuse it instead of guessing.
        if dense != list(range(len(dense))):
            raise ValueError(
                f"mlp_only_layers={raw['mlp_only_layers']} is not the contiguous "
                f"leading range 0..{len(dense) - 1} that 'layer >= "
                "num_dense_layers' requires"
            )
    else:
        raise ValueError(
            "HF config has neither num_dense_layers nor mlp_only_layers"
        )

    for canonical, public in (
        ("num_values", "mova_num_experts"),
        ("num_values_per_tok", "mova_num_experts_per_tok"),
    ):
        if raw.get(canonical) is None:
            if raw.get(public) is None:
                raise ValueError(f"HF config has neither {canonical} nor {public}")
            config[canonical] = raw[public]
            schema[canonical] = public

    if raw.get("rope_theta") is None:
        rope_parameters = raw.get("rope_parameters") or {}
        if "rope_theta" not in rope_parameters:
            raise ValueError(
                "HF config has neither rope_theta nor rope_parameters.rope_theta"
            )
        config["rope_theta"] = rope_parameters["rope_theta"]
        schema["rope_theta"] = "rope_parameters.rope_theta"

    # xLLM splits the attention gate into an on/off flag plus an activation name.
    # The public release only carries `attention_gate_func`; the gate exists iff
    # that is set (that is exactly when a gate projection was trained), and the
    # launcher also passes --model.apply_attn_gate/--model.attn_gate_func.
    if raw.get("attn_gate_func") is None:
        config["attn_gate_func"] = raw.get("attention_gate_func")
        schema["attn_gate_func"] = "attention_gate_func"
    if raw.get("apply_attn_gate") is None:
        config["apply_attn_gate"] = raw.get("attention_gate_func") is not None
        schema["apply_attn_gate"] = "attention_gate_func is not None"

    return config, schema


def expected_layer_keys(
    layer: int, sparse: bool, cfg: dict, attn_gate: str
) -> set[str]:
    prefix = f"model.layers.{layer}"
    keys = {
        f"{prefix}.self_attn.q_proj.weight",
        f"{prefix}.self_attn.k_proj.weight",
        f"{prefix}.self_attn.{attn_gate}.weight",
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.post_attention_layernorm.weight",
    }
    if not sparse:
        keys |= {
            f"{prefix}.self_attn.v_proj.weight",
            f"{prefix}.mlp.gate_proj.weight",
            f"{prefix}.mlp.down_proj.weight",
            f"{prefix}.mlp.up_proj.weight",
        }
        return keys

    keys |= {
        f"{prefix}.self_attn.v_router.weight",
        f"{prefix}.self_attn.v_router.bias",
        f"{prefix}.mlp.gate.weight",
        f"{prefix}.mlp.gate.bias",
        f"{prefix}.mlp.shared_experts.gate_proj.weight",
        f"{prefix}.mlp.shared_experts.down_proj.weight",
        f"{prefix}.mlp.shared_experts.up_proj.weight",
    }
    for value in range(cfg["num_values"]):
        keys.add(f"{prefix}.self_attn.v_experts.{value}.weight")
    for expert in range(cfg["num_experts"]):
        keys |= {
            f"{prefix}.mlp.experts.{expert}.gate_proj.weight",
            f"{prefix}.mlp.experts.{expert}.down_proj.weight",
            f"{prefix}.mlp.experts.{expert}.up_proj.weight",
        }
    return keys


class Source(NamedTuple):
    """One HF artifact after schema normalisation."""

    config: dict  # canonical field names, see canonical_config
    index: dict  # HF weight -> shard map
    index_path: Path  # which index file was actually read
    shards: list[Path]
    attn_gate: str  # resolved self_attn.<name>.weight projection
    schema: dict  # canonical field -> spelling found in the artifact


def validate_source(hf_dir: Path) -> Source:
    config_path = hf_dir / "config.json"
    index_path = next(
        (
            candidate
            for name in INDEX_FILENAMES
            if (candidate := hf_dir / name).is_file()
        ),
        None,
    )
    if index_path is None:
        raise FileNotFoundError(
            f"{hf_dir} has none of {list(INDEX_FILENAMES)}"
        )
    config, schema = canonical_config(json.loads(config_path.read_text()))
    for key, value in EXPECTED.items():
        if config.get(key) != value:
            raise ValueError(
                f"HF config {key}={config.get(key)!r}, expected {value!r} "
                f"(schema: {schema})"
            )
    if float(config.get("rope_theta")) != 10_000_000.0:
        raise ValueError(f"Unexpected rope_theta={config.get('rope_theta')}")
    if (
        config.get("router_score_func") != "sigmoid"
        or float(config.get("router_scaling_factor")) != 2.5
    ):
        raise ValueError("Unexpected router contract")

    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    # Both artifacts use the same three globals; probe which gate spelling this
    # one uses and require it on every layer.
    attn_gate = next(
        (
            name
            for name in ATTN_GATE_WEIGHT_NAMES
            if f"model.layers.0.self_attn.{name}.weight" in weight_map
        ),
        None,
    )
    if attn_gate is None:
        raise ValueError(
            f"HF weights have no self_attn.<{'|'.join(ATTN_GATE_WEIGHT_NAMES)}>"
            ".weight projection"
        )
    schema["attn_gate_weight"] = f"self_attn.{attn_gate}.weight"
    all_expected = {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    for layer in range(config["num_hidden_layers"]):
        all_expected |= expected_layer_keys(
            layer, layer >= config["num_dense_layers"], config, attn_gate
        )
    actual = set(weight_map)
    if actual != all_expected:
        missing = sorted(all_expected - actual)
        extra = sorted(actual - all_expected)
        raise ValueError(
            f"HF key coverage mismatch: missing={missing[:20]}, extra={extra[:20]}"
        )
    shard_paths = sorted({hf_dir / value for value in weight_map.values()})
    if (
        len(shard_paths) != config["num_hidden_layers"]
        or any(not path.is_file() for path in shard_paths)
    ):
        raise ValueError("Expected exactly one existing HF shard per transformer layer")
    return Source(config, index, index_path, shard_paths, attn_gate, schema)


def load_shard(path: Path) -> dict[str, torch.Tensor]:
    """Read one HF shard and return its tensors as FP32.

    safetensors cannot be read by torch.load at all (``mmap=`` is zipfile-only
    and the payload is not a torch pickle), so pick the reader by extension
    instead of assuming the local artifact's ``pytorch_model-*.bin`` layout.

    The base checkpoint is kept in FP32: xLLM builds its parameters in FP32
    (``create_on_gpu`` sets the default dtype) and only casts to the compute
    dtype through FSDP MixedPrecision, so an FP32 partition is what
    ``validate_shapes`` and the trainer both expect. The public release ships
    BF16, and BF16 -> FP32 is exact, so nothing is lost by widening here.
    """
    if path.suffix == ".safetensors":
        tensors = load_file(path, device="cpu")
    else:
        tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {
        name: tensor if tensor.dtype == torch.float32 else tensor.float()
        for name, tensor in tensors.items()
    }


def load_layer(
    hf_dir: Path, index: dict, layer: int, num_layers: int
) -> dict[str, torch.Tensor]:
    prefix = f"model.layers.{layer}."
    filenames = {
        name for key, name in index["weight_map"].items() if key.startswith(prefix)
    }
    if layer == num_layers - 1:
        filenames |= {
            index["weight_map"]["model.embed_tokens.weight"],
            index["weight_map"]["model.norm.weight"],
            index["weight_map"]["lm_head.weight"],
        }
    if len(filenames) != 1:
        raise ValueError(f"Layer {layer} spans unexpected shards: {sorted(filenames)}")
    return load_shard(hf_dir / filenames.pop())


def convert_layer(
    source: dict[str, torch.Tensor],
    layer: int,
    rank: int,
    cfg: dict,
    attn_gate: str,
) -> dict[str, torch.Tensor]:
    hf = f"model.layers.{layer}"
    native = f"layers.{layer}"
    sparse = layer >= cfg["num_dense_layers"]
    expected = expected_layer_keys(layer, sparse, cfg, attn_gate)
    present = {key for key in source if key.startswith(f"{hf}.")}
    if present != expected:
        raise ValueError(
            f"Layer {layer} source mismatch: "
            f"missing={sorted(expected - present)}, extra={sorted(present - expected)}"
        )

    result = {
        f"{native}.norm.weight": native_norm(
            split_clone(source[f"{hf}.input_layernorm.weight"], 0, rank)
        ),
    }
    attn = "mova" if sparse else "attention"
    result[f"{native}.{attn}.wq.weight"] = split_clone(
        unpermute_qk(
            source[f"{hf}.self_attn.q_proj.weight"], cfg["num_attention_heads"]
        ),
        0,
        rank,
    )
    result[f"{native}.{attn}.wk.weight"] = split_clone(
        unpermute_qk(
            source[f"{hf}.self_attn.k_proj.weight"],
            cfg["num_key_value_heads"],
        ),
        0,
        rank,
    )
    result[f"{native}.{attn}.wr.weight"] = split_clone(
        source[f"{hf}.self_attn.{attn_gate}.weight"], 0, rank
    )
    result[f"{native}.{attn}.wo.weight"] = split_clone(
        source[f"{hf}.self_attn.o_proj.weight"], 1, rank
    )

    if not sparse:
        result[f"{native}.attention.wv.weight"] = split_clone(
            source[f"{hf}.self_attn.v_proj.weight"], 0, rank
        )
        result[f"{native}.nffn.norm.weight"] = native_norm(
            split_clone(source[f"{hf}.post_attention_layernorm.weight"], 0, rank)
        )
        result[f"{native}.nffn.fc1.weight"] = split_clone(
            source[f"{hf}.mlp.gate_proj.weight"], 0, rank
        )
        result[f"{native}.nffn.fc2.weight"] = split_clone(
            source[f"{hf}.mlp.down_proj.weight"], 1, rank
        )
        result[f"{native}.nffn.fc3.weight"] = split_clone(
            source[f"{hf}.mlp.up_proj.weight"], 0, rank
        )
        return result

    result[f"{native}.mova.router.weight"] = split_clone(
        source[f"{hf}.self_attn.v_router.weight"], 1, rank
    )
    result[f"{native}.mova.router.bias"] = source[
        f"{hf}.self_attn.v_router.bias"
    ].clone()
    values = torch.stack(
        [
            source[f"{hf}.self_attn.v_experts.{value}.weight"]
            for value in range(cfg["num_values"])
        ],
        dim=0,
    )
    result[f"{native}.mova.wv.weight"] = split_clone(values, 2, rank)
    del values

    result[f"{native}.moe.norm.weight"] = native_norm(
        split_clone(source[f"{hf}.post_attention_layernorm.weight"], 0, rank)
    )
    result[f"{native}.moe.router.weight"] = split_clone(
        source[f"{hf}.mlp.gate.weight"], 1, rank
    )
    result[f"{native}.moe.router.bias"] = source[f"{hf}.mlp.gate.bias"].clone()
    first_expert = rank * cfg["num_experts"] // TP_SIZE
    last_expert = (rank + 1) * cfg["num_experts"] // TP_SIZE
    result[f"{native}.moe.experts.weight1"] = torch.stack(
        [
            source[f"{hf}.mlp.experts.{expert}.gate_proj.weight"]
            for expert in range(first_expert, last_expert)
        ],
        dim=0,
    ).contiguous()
    result[f"{native}.moe.experts.weight2"] = torch.stack(
        [
            source[f"{hf}.mlp.experts.{expert}.down_proj.weight"]
            for expert in range(first_expert, last_expert)
        ],
        dim=0,
    ).contiguous()
    result[f"{native}.moe.experts.weight3"] = torch.stack(
        [
            source[f"{hf}.mlp.experts.{expert}.up_proj.weight"]
            for expert in range(first_expert, last_expert)
        ],
        dim=0,
    ).contiguous()
    result[f"{native}.moe.fc1.weight"] = split_clone(
        source[f"{hf}.mlp.shared_experts.gate_proj.weight"], 1, rank
    )
    result[f"{native}.moe.fc2.weight"] = split_clone(
        source[f"{hf}.mlp.shared_experts.down_proj.weight"], 0, rank
    )
    result[f"{native}.moe.fc3.weight"] = split_clone(
        source[f"{hf}.mlp.shared_experts.up_proj.weight"], 1, rank
    )
    return result


def add_output_weights(
    native: dict[str, torch.Tensor], source: dict[str, torch.Tensor], rank: int
) -> None:
    native["embed.weight"] = split_clone(
        source["model.embed_tokens.weight"], 1, rank
    )
    native["output.final_norm.weight"] = native_norm(
        split_clone(source["model.norm.weight"], 0, rank)
    )
    native["output.output.weight"] = split_clone(
        source["lm_head.weight"], 0, rank
    )


def validate_shapes(state: dict[str, torch.Tensor], cfg: dict) -> None:
    expected_count = 3 + cfg["num_dense_layers"] * 10 + (
        cfg["num_hidden_layers"] - cfg["num_dense_layers"]
    ) * 17
    if len(state) != expected_count:
        raise ValueError(f"Native key count {len(state)}, expected {expected_count}")
    if any(tensor.dtype != torch.float32 for tensor in state.values()):
        raise ValueError("The audited base checkpoint must remain FP32 on disk")
    if state["layers.3.mova.wv.weight"].shape != (64, 1024, 2560 // TP_SIZE):
        raise ValueError(
            f"Unexpected MoVA value shape {state['layers.3.mova.wv.weight'].shape}"
        )
    if state["layers.3.moe.experts.weight1"].shape != (cfg["num_experts"] // TP_SIZE, 768, 2560):
        raise ValueError(
            "Unexpected expert shape "
            f"{state['layers.3.moe.experts.weight1'].shape}"
        )


def native_config(hf_config: dict, source: Path) -> dict:
    return {
        "schema_version": 1,
        "artifact_type": "xllm-model-only-base",
        "source_hf_dir": str(source),
        "model_parallel_size": TP_SIZE,
        "seq_len": 8192,
        "model": {
            "model_dim": hf_config["hidden_size"],
            "num_layers": hf_config["num_hidden_layers"],
            "num_dense_layers": hf_config["num_dense_layers"],
            "num_heads": hf_config["num_attention_heads"],
            "num_kv_heads": hf_config["num_key_value_heads"],
            "head_dim": hf_config["head_dim"],
            "rope_head_dim": hf_config.get(
                "rope_head_dim", hf_config["head_dim"]
            ),
            "rope_base": int(hf_config["rope_theta"]),
            "vocab_size": hf_config["vocab_size"],
            "ffn_hidden_dim": hf_config["intermediate_size"],
            "expert_inter_dim": hf_config["moe_intermediate_size"],
            "num_experts": hf_config["num_experts"],
            "num_activated_experts": hf_config["num_experts_per_tok"],
            "num_shared_experts": hf_config["num_shared_experts"],
            "num_values": hf_config["num_values"],
            "num_activated_values": hf_config["num_values_per_tok"],
            "moe_router_score_func": hf_config["router_score_func"],
            "moe_router_scaling_factor": hf_config["router_scaling_factor"],
            "apply_attn_gate": hf_config["apply_attn_gate"],
            "attn_gate_func": hf_config["attn_gate_func"],
        },
    }


def convert(hf_dir: Path, output_dir: Path, validate_only: bool) -> None:
    source_info = validate_source(hf_dir)
    config = source_info.config
    index = source_info.index
    print(
        f"SOURCE_VALID keys={len(index['weight_map'])} "
        f"shards={len(source_info.shards)} index={source_info.index_path.name}",
        flush=True,
    )
    print(f"SOURCE_SCHEMA {json.dumps(source_info.schema, sort_keys=True)}", flush=True)
    if validate_only:
        return
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    temporary = output_dir.with_name(f".{output_dir.name}.incomplete-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite {temporary}")
    temporary.mkdir(parents=True)
    started = time.time()
    summaries = []
    for rank in range(TP_SIZE):
        native = {}
        for layer in range(config["num_hidden_layers"]):
            source = load_layer(
                hf_dir, index, layer, config["num_hidden_layers"]
            )
            native.update(
                convert_layer(source, layer, rank, config, source_info.attn_gate)
            )
            if layer == config["num_hidden_layers"] - 1:
                add_output_weights(native, source, rank)
            del source
            gc.collect()
            print(f"tp={rank} converted layer={layer}", flush=True)
        validate_shapes(native, config)
        tensor_count = len(native)
        numel = sum(tensor.numel() for tensor in native.values())
        checkpoint_dir = temporary / f"full_model.tp{rank:02d}"
        dist_ckpt.save(native, checkpoint_id=checkpoint_dir, no_dist=True)
        metadata = dist_ckpt.FileSystemReader(checkpoint_dir).read_metadata()
        if set(metadata.state_dict_metadata) != set(native):
            raise ValueError(f"DCP metadata key mismatch for tp={rank}")
        summaries.append(
            {"tp_rank": rank, "tensor_count": tensor_count, "numel": numel}
        )
        del native, metadata
        gc.collect()
        print(f"tp={rank} saved tensors={tensor_count} numel={numel}", flush=True)

    xllm_config = native_config(config, hf_dir)
    (temporary / "config.json").write_text(
        json.dumps(xllm_config, indent=2, sort_keys=True) + "\n"
    )
    provenance = hf_dir / "PROVENANCE.json"
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "source_hf_dir": str(hf_dir),
        "source_config_sha256": sha256(hf_dir / "config.json"),
        "source_index_sha256": sha256(source_info.index_path),
        "source_provenance_sha256": sha256(provenance)
        if provenance.is_file()
        else None,
        "source_config_schema": source_info.schema,
        "elapsed_seconds": time.time() - started,
        "partitions": summaries,
    }
    (temporary / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (temporary / "READY").write_text("COMPLETE\n")
    shutil.move(str(temporary), str(output_dir))
    print(f"CONVERSION_COMPLETE output={output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--tp-size", type=int, default=2, help="tensor-parallel partitions to write (1 or 2)")
    args = parser.parse_args()
    global TP_SIZE
    TP_SIZE = args.tp_size
    convert(args.hf_dir.resolve(), args.output_dir.resolve(), args.validate_only)


if __name__ == "__main__":
    main()
