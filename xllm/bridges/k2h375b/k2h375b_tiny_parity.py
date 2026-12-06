#!/usr/bin/env python3
"""Tiny-model parity check for xllm/bridges/k2h375b/convert_hf_k2h375b_to_xllm.py.

Two stages, because the released HF modeling code (modeling_k2_horizon.py)
needs transformers>=5 while the xLLM training env pins transformers 4.x:

  make-hf   (transformers>=5 env)  build a tiny K2-Horizon from the released
            model's own config/modeling code (partial RoPE, dense prefix, MoE
            with sigmoid+choice-bias router, shared expert), randomize every
            weight, save it as safetensors + index, and save reference logits.
  check     (xLLM training env)   run the converter on that HF dir, load the
            TP=1 partition into a tiny xLLM ``Transformer`` built from the same
            sizes (strict key match), compare logits with the HF reference, and
            check the TP=2 partitions re-assemble to the TP=1 tensors.

Both stages are CPU-only and fp32.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

TINY = dict(
    hidden_size=64, num_hidden_layers=3, mlp_only_layers=[0], num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, rope_head_dim=8, intermediate_size=96,
    moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2, num_shared_experts=1,
    vocab_size=128, layernorm_num_groups=1, max_position_embeddings=4096,
)
SEQ_LEN = 40


def make_hf(args) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM
    from safetensors.torch import save_file

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = AutoConfig.from_pretrained(args.real_hf_dir, trust_remote_code=True)
    for key, value in TINY.items():
        setattr(config, key, value)
    config.dtype = "float32"
    model = AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, attn_implementation="eager", dtype=torch.float32
    ).eval()
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(1.0 + 0.2 * torch.randn(param.shape, generator=generator))
            elif name.endswith("gate.bias"):
                # Large enough to change which experts win, so the choice-bias path is exercised.
                param.copy_(0.5 * torch.randn(param.shape, generator=generator))
            else:
                param.copy_(0.08 * torch.randn(param.shape, generator=generator))
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model.safetensors" for k in sorted(state)}}, indent=1))
    config.save_pretrained(out)
    tokens = torch.randint(0, TINY["vocab_size"], (2, SEQ_LEN), generator=generator)
    with torch.no_grad():
        logits = model(input_ids=tokens).logits.float()
    torch.save({"tokens": tokens, "logits": logits}, out / "reference.pt")
    print(f"MAKE_HF_OK out={out} params={sum(v.numel() for v in state.values())}")


def _xllm_model(cfg):
    from types import SimpleNamespace
    from xllm.config import ModelConf
    from xllm.models.transformer import Transformer

    conf = ModelConf(
        arch="transformer", num_layers=cfg["num_hidden_layers"], num_dense_layers=cfg["num_dense_layers"],
        model_dim=cfg["hidden_size"], num_heads=cfg["num_attention_heads"],
        num_kv_heads=cfg["num_key_value_heads"], head_dim=cfg["head_dim"],
        rope_head_dim=cfg["rope_head_dim"], rope_base=cfg["rope_theta"],
        ffn_hidden_dim=cfg["intermediate_size"], swiglu=True,
        num_experts=cfg["num_experts"], num_activated_experts=cfg["num_experts_per_tok"],
        num_shared_experts=cfg["num_shared_experts"], expert_inter_dim=cfg["moe_intermediate_size"],
        moe_router_score_func=cfg["router_score_func"], moe_router_bias=cfg["moe_gate_bias"],
        moe_router_bias_update_rate=1e-3,
        moe_router_scaling_factor=cfg["router_scaling_factor"], apply_rmsnorm=True,
        layernorm_num_groups=cfg["layernorm_num_groups"], norm_eps=cfg["rms_norm_eps"],
        vocab_size=cfg["vocab_size"], apply_attn_gate=False, qknorm=False, efficient_attn=None,
        chunk_size=16, init_mode="he",
    )
    tokenizer = SimpleNamespace(bos_id=0, eos_id=1, pad_id=2, vocab_size=cfg["vocab_size"])
    return Transformer(conf, tokenizer).eval()


def check(args) -> None:
    root = Path(__file__).resolve().parents[3]  # xllm/bridges/k2h375b/ -> repository root
    for path in (root, Path(__file__).resolve().parent, root / "tests"):
        sys.path.insert(0, str(path))
    import convert_hf_k2h375b_to_xllm as conv
    from tiny_transformer import cpu_ops

    hf_dir = Path(args.hf_dir)
    source = conv.validate_source(hf_dir, expected=None)
    cfg = source.config
    reader = conv.ShardReader(hf_dir, source.weight_map)
    tp1 = conv.convert_partition(reader, cfg, 0, 1, log=None)

    # 1) logits parity at TP=1, strict key match against the real xLLM module tree.
    model = _xllm_model(cfg)
    missing, unexpected = model.load_state_dict(tp1, strict=False)
    if missing or unexpected:
        raise SystemExit(f"KEY_MISMATCH missing={missing} unexpected={unexpected}")
    reference = torch.load(hf_dir / "reference.pt")
    with torch.no_grad(), cpu_ops():
        logits, _, _ = model(reference["tokens"], False)
    logits = logits.float()
    ref = reference["logits"]
    diff = (logits - ref).abs()
    agree = (logits.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"LOGITS max|d|={diff.max().item():.3e} mean|d|={diff.mean().item():.3e} "
          f"ref_scale={ref.abs().mean().item():.3e} argmax_agree={agree:.4f}")
    if not diff.max().item() < 1e-4 or agree != 1.0:
        raise SystemExit("PARITY_FAIL")

    # 2) TP=2 partitions re-assemble to the TP=1 tensors (same split dims as the
    #    MoVA converter; routed experts partitioned by expert index).
    parts = [conv.convert_partition(reader, cfg, r, 2, log=None) for r in range(2)]
    for key, full in tp1.items():
        shards = [p[key] for p in parts]
        if key.endswith("moe.router.bias"):
            ok = all(torch.equal(s, full) for s in shards)
        else:
            ok = any(
                torch.equal(torch.cat(shards, dim=d), full)
                for d in range(full.dim()) if shards[0].shape[d] * 2 == full.shape[d]
            )
        if not ok:
            raise SystemExit(f"TP2_SPLIT_FAIL {key} full={tuple(full.shape)} shard={tuple(shards[0].shape)}")
    print(f"TP2_SPLIT_OK tensors={len(tp1)}")
    print("TINY_PARITY_PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-hf")
    a.add_argument("--real-hf-dir", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("check")
    b.add_argument("--hf-dir", required=True)
    args = parser.parse_args()
    {"make-hf": make_hf, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
