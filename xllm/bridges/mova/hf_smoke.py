#!/usr/bin/env python3
"""Smoke-test the K2-Horizon custom HF code under the *installed* transformers.

The checkpoint's config says `transformers_version: 5.13.0` but the runtime has
4.57.3, and `huggingface/generate.py` (the Jacobi decoder) pokes at internals
(`DynamicCache.layers[*].keys/.values`) that moved between those releases.
This builds a *tiny random* K2-Horizon (no checkpoint weights, a few MB) and
checks: import, causal prefill + cached continuation, and cache trimming.
"""

from __future__ import annotations

import os
import sys

import torch

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
SRC = os.environ.get("MOVA_SOURCE_HF_DIR", "IFM/K2-Horizon-MoVA-36B-A4B")


def main() -> None:
    sys.path.insert(0, SRC)
    import transformers
    from transformers.cache_utils import DynamicCache
    from transformers import AutoConfig

    print(f"VERSIONS transformers={transformers.__version__} torch={torch.__version__}")

    cfg = AutoConfig.from_pretrained(SRC, trust_remote_code=True)
    print(f"CONFIG_OK model_type={cfg.model_type} vocab={cfg.vocab_size} "
          f"layers={cfg.num_hidden_layers}")

    # Shrink hard: keep every MoVA/MoE branch live, drop the width.
    cfg.num_hidden_layers = 4
    cfg.hidden_size = 128
    cfg.intermediate_size = 192
    cfg.moe_intermediate_size = 96
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 32
    cfg.rope_head_dim = 32
    cfg.num_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.mova_num_experts = 8
    cfg.mova_num_experts_per_tok = 2
    cfg.num_shared_experts = 1
    cfg.vocab_size = 512
    cfg.dtype = "float32"
    cfg._attn_implementation = "eager"

    from modeling_k2_horizon import K2HorizonForCausalLM

    torch.manual_seed(0)
    model = K2HorizonForCausalLM(cfg).eval()
    print(f"MODEL_OK params={sum(p.numel() for p in model.parameters()):,}")

    ids = torch.randint(0, cfg.vocab_size, (1, 12))

    # 1) plain causal prefill, no cache
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    print(f"PREFILL_OK logits={tuple(out.logits.shape)} finite={bool(out.logits.isfinite().all())}")

    # 2) cached prefill + 1-token continuation, and does the cache land
    #    where huggingface/generate.py expects it?
    cache = DynamicCache(config=cfg)
    with torch.no_grad():
        o1 = model(input_ids=ids[:, :8], past_key_values=cache, use_cache=True,
                   cache_position=torch.arange(0, 8))
        o2 = model(input_ids=ids[:, 8:12], past_key_values=o1.past_key_values, use_cache=True,
                   cache_position=torch.arange(8, 12))
    pkv = o2.past_key_values
    print(f"CACHED_OK cache_len={pkv.get_seq_length()} logits={tuple(o2.logits.shape)}")

    if not hasattr(pkv, "layers"):
        print("TRIM_INCOMPATIBLE no DynamicCache.layers")
    else:
        l0 = pkv.layers[0]
        keys = getattr(l0, "keys", None)
        print(f"TRIM_LAYER keys_attr={keys is not None} "
              f"shape={tuple(keys.shape) if keys is not None else None} "
              f"attrs={[a for a in ('keys', 'values', 'cumulative_length') if hasattr(l0, a)]}")
        n = keys.shape[-2]
        l0.keys = l0.keys[..., :-3, :]
        l0.values = l0.values[..., :-3, :]
        if hasattr(l0, "cumulative_length"):
            l0.cumulative_length = max(0, l0.cumulative_length - 3)
        print(f"TRIM_OK new_shape={tuple(l0.keys.shape)}")

    # 3) the exact call shape huggingface/generate.py uses
    with torch.no_grad():
        o3 = model(input_ids=ids[:, 8:12], past_key_values=pkv, use_cache=True,
                   cache_position=torch.arange(8, 12))
    print(f"JACOBI_CALL_OK logits={tuple(o3.logits.shape)} "
          f"finite={bool(o3.logits.isfinite().all())}")
    print("ALL_OK")


if __name__ == "__main__":
    main()