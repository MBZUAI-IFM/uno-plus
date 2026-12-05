#!/usr/bin/env python
import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_ckpt
from accelerate import init_empty_weights
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoTokenizer


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def install_flash_attn_stubs_for_cpu_conversion():
    """Allow importing modeling_sdar on CPU-only nodes during checkpoint conversion."""
    if torch.cuda.is_available():
        return

    import types
    from importlib.machinery import ModuleSpec

    def _not_available(*args, **kwargs):
        raise RuntimeError("flash_attn stub was called during CPU-only checkpoint conversion")

    flash_attn = types.ModuleType("flash_attn")
    flash_attn.__spec__ = ModuleSpec("flash_attn", loader=None)
    flash_attn.__version__ = "0.0.0"
    flash_attn.flash_attn_func = _not_available
    flash_attn.flash_attn_varlen_func = _not_available

    bert_padding = types.ModuleType("flash_attn.bert_padding")
    bert_padding.__spec__ = ModuleSpec("flash_attn.bert_padding", loader=None)
    bert_padding.index_first_axis = _not_available
    bert_padding.pad_input = _not_available
    bert_padding.unpad_input = _not_available

    layer_norm = types.ModuleType("flash_attn.ops.triton.layer_norm")
    layer_norm.__spec__ = ModuleSpec("flash_attn.ops.triton.layer_norm", loader=None)
    layer_norm.rms_norm_fn = _not_available

    ops = types.ModuleType("flash_attn.ops")
    ops.__spec__ = ModuleSpec("flash_attn.ops", loader=None)
    triton = types.ModuleType("flash_attn.ops.triton")
    triton.__spec__ = ModuleSpec("flash_attn.ops.triton", loader=None)

    sys.modules.setdefault("flash_attn", flash_attn)
    sys.modules.setdefault("flash_attn.bert_padding", bert_padding)
    sys.modules.setdefault("flash_attn.ops", ops)
    sys.modules.setdefault("flash_attn.ops.triton", triton)
    sys.modules.setdefault("flash_attn.ops.triton.layer_norm", layer_norm)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a block-diffusion FSDP/DCP checkpoint to a HuggingFace checkpoint."
    )
    parser.add_argument("--checkpoint_dir", required=True, help="checkpoint_XXXXXX directory.")
    parser.add_argument("--base_model_dir", required=True, help="SDAR HF model directory used for training.")
    parser.add_argument("--output_dir", required=True, help="Directory to write the converted HF checkpoint.")
    parser.add_argument("--max_shard_size", default="5GB")
    parser.add_argument(
        "--save_dtype",
        default=None,
        help="Cast weights to this dtype before saving, e.g. bfloat16 or float16. Default: keep model dtype.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def copy_optional_runtime_files(base_model_dir: Path, output_dir: Path):
    for filename in (
        "modeling_sdar.py",
        "configuration_sdar.py",
        "fused_linear_diffusion_cross_entropy.py",
        "__init__.py",
        *TOKENIZER_FILES,
    ):
        src = base_model_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / filename)

    for src in base_model_dir.glob("tokenization_*.py"):
        shutil.copy2(src, output_dir / src.name)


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
    install_flash_attn_stubs_for_cpu_conversion()
    from configuration_sdar import SDARConfig
    from modeling_sdar import SDARForCausalLM

    config = SDARConfig.from_pretrained(str(base_model_dir))
    with init_empty_weights():
        model = SDARForCausalLM(config)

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

    model.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    tokenizer.save_pretrained(str(output_dir))

    copy_optional_runtime_files(base_model_dir, output_dir)

    print(f"Converted {checkpoint_dir} -> {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
