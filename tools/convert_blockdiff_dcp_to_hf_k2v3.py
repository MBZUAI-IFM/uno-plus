#!/usr/bin/env python
"""Convert a legacy BBQ k2v3 / XllmForCausalLM FSDP/DCP checkpoint to a HuggingFace
checkpoint, for SGLang serving / eval. Mirror of convert_blockdiff_dcp_to_hf.py but for the
Xllm architecture instead of SDAR."""
import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_ckpt
from accelerate import init_empty_weights
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="k2v3 I-DLM DCP checkpoint -> HuggingFace.")
    parser.add_argument("--checkpoint_dir", required=True, help="checkpoint_XXXXXX directory.")
    parser.add_argument("--base_model_dir", required=True, help="k2v3 HF model dir used for training (configuration_xllm.py + modeling_xllm.py).")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_shard_size", default="5GB")
    parser.add_argument("--save_dtype", default=None,
                        help="Cast weights to this dtype before saving (e.g. bfloat16, float16). "
                             "Default: keep the model's config dtype (often float32 -> large export).")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    model_dcp_dir = checkpoint_dir / "sharded_model.tp00"
    base_model_dir = Path(args.base_model_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not model_dcp_dir.is_dir():
        raise FileNotFoundError(f"Missing DCP model directory: {model_dcp_dir}")
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    if str(base_model_dir) not in sys.path:
        sys.path.insert(0, str(base_model_dir))
    from configuration_xllm import XllmConfig
    from modeling_xllm import XllmForCausalLM

    config = XllmConfig.from_pretrained(str(base_model_dir))
    with init_empty_weights():
        model = XllmForCausalLM(config)

    metadata = FileSystemReader(str(model_dcp_dir)).read_metadata()
    state_dict = {}
    for key, param in model.state_dict().items():
        if key not in metadata.state_dict_metadata:
            raise KeyError(f"Checkpoint is missing model key: {key}")
        state_dict[key] = torch.empty(param.shape, dtype=param.dtype, device="cpu")

    missing = sorted(set(metadata.state_dict_metadata) - set(state_dict))
    if missing:
        print(f"Warning: ignoring {len(missing)} extra checkpoint keys, e.g. {missing[:5]}")

    dist_ckpt.load(state_dict, checkpoint_id=str(model_dcp_dir))
    model.load_state_dict(state_dict, assign=True)

    if args.save_dtype is not None:
        target_dtype = getattr(torch, args.save_dtype)
        print(f"Casting model weights to {target_dtype} before saving")
        model = model.to(target_dtype)
        model.config.torch_dtype = args.save_dtype

    model.save_pretrained(str(output_dir), safe_serialization=True, max_shard_size=args.max_shard_size)
    AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True).save_pretrained(str(output_dir))

    for filename in ("modeling_xllm.py", "configuration_xllm.py", "__init__.py"):
        src = base_model_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)

    generation_config = base_model_dir / "generation_config.json"
    if generation_config.exists():
        shutil.copy2(generation_config, output_dir / "generation_config.json")

    print(f"Converted {checkpoint_dir} -> {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
