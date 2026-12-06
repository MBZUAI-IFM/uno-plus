"""Reverse converter: HuggingFace (XllmForCausalLM export) -> xllm-native logical state dict.

This is the exact inverse of ``xllm_to_hf_main.py``. It only handles the dense,
TP=1, no-MoE, no-qknorm case (which is what k2v3-7B / bbq_8b is); MoE / q-k-norm
branches are intentionally asserted out so we fail loudly if a checkpoint needs them.

Pipeline (see README): this script produces ``model.tp00.pt`` (a plain torch save of
the xllm-native state dict). Feed it to ``xllm/bridges/convert_checkpoint_format.py torch2fsdp``
to obtain the DCP ``full_model.tp00`` that the trainers and ``python -m xllm.eval`` can load.

Run the built-in round-trip self-test (no real weights needed) with:
    python -m xllm.bridges.huggingface.hf_to_xllm_main selftest
"""
import os
import json
import math
import torch
import fire
import tqdm

from xllm.bridges.huggingface.xllm_to_hf_main import (
    ATTENTION_PARAMS,
    DENSE_PARAMS,
    OTHER_PARAMS,
    permute_qk,
    convert_state_dict_xllm_to_hf,
)


# ---- inverse of the rope-slice permutation in xllm_to_hf_main.permute_qk ----
def inverse_permute_qk(w, n_heads, dim1, dim2):
    """Inverse of permute_qk.

    Forward:  reshape(H, d, 2, dim2).transpose(1,2).reshape(dim1, dim2)
    Inverse:  reshape(H, 2, d, dim2).transpose(1,2).reshape(dim1, dim2)
    where d = dim1 // H // 2.
    """
    if w.shape != (dim1, dim2):
        raise ValueError(f"{tuple(w.shape)=} != {(dim1, dim2)=}")
    d = dim1 // n_heads // 2
    return w.reshape(n_heads, 2, d, dim2).transpose(1, 2).reshape(dim1, dim2)


def _hf_to_xllm_keymap():
    """Build {hf_key_template: (xllm_key_template, kind)} for the dense path.

    kind in {"plain", "norm", "qk_q", "qk_k"}.
    We reuse the exact tables from the forward converter so the two never drift.
    """
    mapping = {}
    for xllm_key, hf_key, _ in ATTENTION_PARAMS + DENSE_PARAMS:
        if xllm_key.endswith(".query_norm.weight") or xllm_key.endswith(".key_norm.weight"):
            # qknorm not present in k2v3-7B; refuse rather than guess.
            mapping[hf_key] = (xllm_key, "qknorm_unsupported")
        elif xllm_key.endswith(".attention.wq.weight"):
            mapping[hf_key] = (xllm_key, "qk_q")
        elif xllm_key.endswith(".attention.wk.weight"):
            mapping[hf_key] = (xllm_key, "qk_k")
        elif xllm_key.endswith(".norm.weight"):
            mapping[hf_key] = (xllm_key, "norm")
        else:
            mapping[hf_key] = (xllm_key, "plain")
    for xllm_key, hf_key, _ in OTHER_PARAMS:
        if xllm_key.endswith(".final_norm.weight"):
            mapping[hf_key] = (xllm_key, "norm")
        else:
            mapping[hf_key] = (xllm_key, "plain")
    return mapping


def convert_state_dict_hf_to_xllm(hf_state_dict, cfg):
    """cfg: dict-like with num_hidden_layers, hidden_size, num_attention_heads,
    num_key_value_heads, head_dim, num_experts (must be 0), query_key_norm (must be False)."""
    assert int(cfg["num_experts"]) == 0, "MoE reverse path not implemented (num_experts must be 0)"
    assert not bool(cfg["query_key_norm"]), "qknorm reverse path not implemented (query_key_norm must be False)"

    H = cfg["num_attention_heads"]
    KV = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    hidden = cfg["hidden_size"]
    keymap = _hf_to_xllm_keymap()

    xllm_sd = {}
    for layer in range(cfg["num_hidden_layers"]):
        for hf_tmpl, (xllm_tmpl, kind) in keymap.items():
            if "{layer}" not in hf_tmpl:
                continue
            hf_key = hf_tmpl.format(layer=layer)
            xllm_key = xllm_tmpl.format(layer=layer)
            if hf_key not in hf_state_dict:
                continue
            w = hf_state_dict[hf_key]
            if kind == "norm":
                xllm_sd[xllm_key] = w - 1.0
            elif kind == "qk_q":
                xllm_sd[xllm_key] = inverse_permute_qk(w, n_heads=H, dim1=H * hd, dim2=hidden)
            elif kind == "qk_k":
                xllm_sd[xllm_key] = inverse_permute_qk(w, n_heads=KV, dim1=KV * hd, dim2=hidden)
            elif kind == "qknorm_unsupported":
                raise NotImplementedError(f"qknorm key present but unsupported: {hf_key}")
            else:
                xllm_sd[xllm_key] = w

    # non-layer params (embed / final_norm / lm_head)
    for hf_tmpl, (xllm_tmpl, kind) in keymap.items():
        if "{layer}" in hf_tmpl:
            continue
        if hf_tmpl not in hf_state_dict:
            continue
        w = hf_state_dict[hf_tmpl]
        xllm_sd[xllm_tmpl] = (w - 1.0) if kind == "norm" else w

    return xllm_sd


def _selftest_cfg():
    # small but structurally identical: H=4, KV=2, hd=8, hidden=32, 2 layers
    return dict(num_hidden_layers=2, hidden_size=32, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, num_experts=0, query_key_norm=False)


def selftest():
    """CPU-only round-trip: random HF state dict -> xllm -> HF' ; assert HF' == HF.

    This validates the key map, the +-1 norm convention, and (critically) that
    inverse_permute_qk is the exact inverse of permute_qk -- without touching the
    36GB real weights or any GPU."""
    import types
    cfg = _selftest_cfg()
    H, KV, hd, hidden, L = (cfg["num_attention_heads"], cfg["num_key_value_heads"],
                            cfg["head_dim"], cfg["hidden_size"], cfg["num_hidden_layers"])
    inter = 64
    vocab = 50
    torch.manual_seed(0)

    hf = {}
    for l in range(L):
        hf[f"model.layers.{l}.self_attn.q_proj.weight"] = torch.randn(H * hd, hidden)
        hf[f"model.layers.{l}.self_attn.k_proj.weight"] = torch.randn(KV * hd, hidden)
        hf[f"model.layers.{l}.self_attn.v_proj.weight"] = torch.randn(KV * hd, hidden)
        hf[f"model.layers.{l}.self_attn.o_proj.weight"] = torch.randn(hidden, H * hd)
        hf[f"model.layers.{l}.input_layernorm.weight"] = torch.randn(hidden)
        hf[f"model.layers.{l}.post_attention_layernorm.weight"] = torch.randn(hidden)
        hf[f"model.layers.{l}.mlp.gate_proj.weight"] = torch.randn(inter, hidden)
        hf[f"model.layers.{l}.mlp.down_proj.weight"] = torch.randn(hidden, inter)
        hf[f"model.layers.{l}.mlp.up_proj.weight"] = torch.randn(inter, hidden)
    hf["model.embed_tokens.weight"] = torch.randn(vocab, hidden)
    hf["model.norm.weight"] = torch.randn(hidden)
    hf["lm_head.weight"] = torch.randn(vocab, hidden)

    xllm_sd = convert_state_dict_hf_to_xllm(hf, cfg)

    # forward-convert back to HF using the repo's own forward function
    fake_cfg = types.SimpleNamespace(
        num_hidden_layers=L, num_experts=0, hidden_size=hidden,
        num_attention_heads=H, num_key_value_heads=KV, head_dim=hd,
        mlp_only_layers=list(range(L)))
    hf_roundtrip = convert_state_dict_xllm_to_hf(
        hf_state_dict=hf, hf_config=fake_cfg, xllm_state_dict=xllm_sd)

    assert set(hf_roundtrip) == set(hf), (set(hf) - set(hf_roundtrip), set(hf_roundtrip) - set(hf))
    # permute/key parts must be bitwise exact; only the norm +-1 round-trip may
    # carry fp32 rounding (~1e-7), so split the check by kind.
    max_perm, max_norm = 0.0, 0.0
    for k in hf:
        d = (hf_roundtrip[k] - hf[k]).abs().max().item()
        if k.endswith("layernorm.weight") or k == "model.norm.weight":
            max_norm = max(max_norm, d)
        else:
            max_perm = max(max_perm, d)
    print(f"round-trip keys matched: {len(hf)}; "
          f"max|Δ| non-norm = {max_perm:.3e} (must be 0), norm = {max_norm:.3e} (fp32 rounding ok)")
    assert max_perm == 0.0, "non-norm round-trip is NOT exact -- key map / permute is wrong"
    assert max_norm < 1e-5, "norm round-trip drift too large -- +-1 convention is wrong"
    print("SELFTEST PASSED: key map + inverse_permute_qk exact; norm +-1 within fp32 rounding.")


def _load_hf_state_dict(hf_dir):
    safetensors_index = os.path.join(hf_dir, "model.safetensors.index.json")
    pytorch_index = os.path.join(hf_dir, "pytorch_model.bin.index.json")
    if os.path.exists(safetensors_index):
        from safetensors.torch import load_file
        idx = json.load(open(safetensors_index))
        load_shard = lambda path: load_file(path)
    elif os.path.exists(pytorch_index):
        idx = json.load(open(pytorch_index))
        load_shard = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or pytorch_model.bin.index.json in {hf_dir}"
        )
    files = sorted(set(idx["weight_map"].values()))
    sd = {}
    for f in tqdm.tqdm(files, desc="loading HF shards"):
        sd.update(load_shard(os.path.join(hf_dir, f)))
    return sd


def convert(hf_dir, torch_dir, dtype="float32"):
    """Load HF export at hf_dir, write xllm-native model.tp00.pt into torch_dir."""
    cfg_json = json.load(open(os.path.join(hf_dir, "config.json")))
    cfg = dict(
        num_hidden_layers=cfg_json["num_hidden_layers"],
        hidden_size=cfg_json["hidden_size"],
        num_attention_heads=cfg_json["num_attention_heads"],
        num_key_value_heads=cfg_json["num_key_value_heads"],
        head_dim=cfg_json["head_dim"],
        num_experts=cfg_json.get("num_experts", 0),
        query_key_norm=cfg_json.get("query_key_norm", False),
    )
    print(f"cfg={cfg}")
    hf_sd = _load_hf_state_dict(hf_dir)
    print(f"loaded {len(hf_sd)} HF tensors")
    # Do the RMSNorm zero-centering in the requested output dtype.  Performing
    # ``bf16_weight - 1`` first and only then casting to fp32 loses up to one
    # BF16 ULP, even though the requested native checkpoint is float32.
    td = torch.float32 if dtype == "float32" else torch.bfloat16
    hf_sd = {k: v.to(td) for k, v in hf_sd.items()}
    xllm_sd = convert_state_dict_hf_to_xllm(hf_sd, cfg)
    xllm_sd = {k: v.to(td).contiguous() for k, v in xllm_sd.items()}
    os.makedirs(torch_dir, exist_ok=True)
    out = os.path.join(torch_dir, "model.tp00.pt")
    torch.save(xllm_sd, out)
    print(f"wrote {len(xllm_sd)} xllm tensors -> {out}")
    print("next: python xllm/bridges/convert_checkpoint_format.py torch2fsdp <fsdp_dir> "
          f"{torch_dir} 1")


def roundtrip_real(hf_dir, pt_path):
    """Real-weights tensor round-trip: HF -> (the .pt we produced) -> HF', assert HF'==HF.

    Proves the actual 34GB conversion produced correct xllm tensors (non-norm bitwise
    exact, norm within fp32 rounding), using the repo's own forward converter."""
    import types
    cfg_json = json.load(open(os.path.join(hf_dir, "config.json")))
    fake_cfg = types.SimpleNamespace(
        num_hidden_layers=cfg_json["num_hidden_layers"], num_experts=0,
        hidden_size=cfg_json["hidden_size"],
        num_attention_heads=cfg_json["num_attention_heads"],
        num_key_value_heads=cfg_json["num_key_value_heads"],
        head_dim=cfg_json["head_dim"],
        mlp_only_layers=list(range(cfg_json["num_hidden_layers"])))
    hf_sd = _load_hf_state_dict(hf_dir)
    xllm_sd = torch.load(pt_path, map_location="cpu")
    hf2 = convert_state_dict_xllm_to_hf(hf_state_dict=hf_sd, hf_config=fake_cfg, xllm_state_dict=xllm_sd)
    assert set(hf2) == set(hf_sd), (set(hf_sd) - set(hf2), set(hf2) - set(hf_sd))
    max_perm, max_norm = 0.0, 0.0
    for k in hf_sd:
        d = (hf2[k].float() - hf_sd[k].float()).abs().max().item()
        if k.endswith("layernorm.weight") or k == "model.norm.weight":
            max_norm = max(max_norm, d)
        else:
            max_perm = max(max_perm, d)
    print(f"[roundtrip_real] keys={len(hf_sd)} max|Δ| non-norm={max_perm:.3e} (must be 0) "
          f"norm={max_norm:.3e} (fp32 ok)")
    assert max_perm == 0.0, "REAL round-trip non-norm NOT exact -- conversion is wrong"
    assert max_norm < 1e-5, "REAL norm round-trip drift too large"
    print("[roundtrip_real] PASSED")


def verify_dcp(pt_path, dcp_dir):
    """Format round-trip: read the DCP back to a dict and assert it equals the input .pt.

    Proves torch2fsdp wrote a faithful, loadable DCP."""
    import tempfile
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    src = torch.load(pt_path, map_location="cpu")
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "back.pt")
        dcp_to_torch_save(dcp_dir, tmp)
        back = torch.load(tmp, map_location="cpu")
    assert set(back) == set(src), (set(src) - set(back), set(back) - set(src))
    mx = max((back[k].float() - src[k].float()).abs().max().item() for k in src)
    print(f"[verify_dcp] keys={len(src)} max|Δ(.pt vs DCP→.pt)|={mx:.3e}")
    assert mx == 0.0, "DCP is NOT a faithful copy of the .pt"
    print("[verify_dcp] PASSED")


if __name__ == "__main__":
    fire.Fire({"selftest": selftest, "convert": convert,
               "roundtrip_real": roundtrip_real, "verify_dcp": verify_dcp})
