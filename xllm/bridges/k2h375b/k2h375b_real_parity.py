#!/usr/bin/env python3
"""Real-weight parity: HF K2-Horizon-375B vs the converted xLLM base.

  hf-ref  (transformers>=5 env, one 8-GPU node): load the HF release in bf16
          with device_map="auto", run a few fixed texts, save token ids, the
          per-token target log-probs and the argmax predictions.
  xllm    (training env, srun over N nodes, one process per GPU): build
          ``k2moe-375B-a23B`` with the same overrides as the launcher, load the
          converted base through ``xllm.lora_checkpoint.load_base_model_weights``
          (the path the trainer uses), run the same token ids in bf16 and compare.

Both sides run bf16, so agreement is expected up to kernel rounding, not
bitwise: the check fails on a mean NLL gap above 0.02 nats/token or top-1
agreement below 0.95. A layout error (q/k permutation, RoPE split, norm offset,
expert partition) shows up as an NLL gap of whole nats.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

TEXTS = [
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. "
    "The capital of Spain is Madrid, and the capital of Portugal is Lisbon.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n"
    "for i in range(10):\n    print(i, fibonacci(i))\n",
    "Photosynthesis is the process by which green plants and some other organisms use sunlight to "
    "synthesize foods from carbon dioxide and water. Photosynthesis in plants generally involves the "
    "green pigment chlorophyll and generates oxygen as a byproduct.",
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
    "in May. How many clips did Natalia sell altogether in April and May?\nAnswer: In May she sold "
    "48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips. The answer is 72.",
]


def _metrics(logits: torch.Tensor, ids: torch.Tensor):
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    target = ids[1:]
    token_lp = logprobs[:-1].gather(-1, target[:, None]).squeeze(-1)
    return token_lp, logprobs[:-1].argmax(-1)


def hf_ref(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf_dir)
    # Load on CPU, then spread the decoder layers over the visible GPUs by hand
    # (no accelerate in the env, so no device_map); a forward pre-hook moves each
    # module's tensor inputs to that module's device.
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_dir, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager",
    ).eval()
    n_gpu = torch.cuda.device_count()
    layers = model.model.layers
    placement = [(model.model.embed_tokens, 0), (model.model.rotary_emb, 0),
                 (model.model.norm, n_gpu - 1), (model.lm_head, n_gpu - 1)]
    placement += [(layer, i * n_gpu // len(layers)) for i, layer in enumerate(layers)]

    def to_device(value, device):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, (tuple, list)):
            return type(value)(to_device(v, device) for v in value)
        if isinstance(value, dict):
            return {k: to_device(v, device) for k, v in value.items()}
        return value

    for module, gpu in placement:
        device = torch.device("cuda", gpu)
        module.to(device)
        module.register_forward_pre_hook(
            lambda m, a, k, device=device: (to_device(a, device), to_device(k, device)), with_kwargs=True)
    out = []
    for text in TEXTS:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        ids = torch.cat([torch.tensor([tokenizer.bos_token_id or 0]), ids])
        with torch.no_grad():
            logits = model(input_ids=ids[None].to("cuda:0"), use_cache=False).logits[0].float().cpu()
        token_lp, argmax = _metrics(logits, ids)
        print(f"HF len={len(ids)} nll={-token_lp.mean().item():.4f}", flush=True)
        out.append({"ids": ids, "token_lp": token_lp, "argmax": argmax})
    torch.save(out, args.out)
    print(f"HF_REF_OK {args.out}")


def xllm_check(args) -> None:
    root = Path(__file__).resolve().parents[3]  # xllm/bridges/k2h375b/ -> repository root
    sys.path.insert(0, str(root))
    import torch.distributed as dist
    from types import SimpleNamespace
    from xllm.models.transformer import ConfStore
    from xllm.logger import initialize_logger
    from xllm.utils import setup_env
    from xllm.reloading import init_distributed_mode
    from xllm.distributed import get_data_parallel_world_size
    from xllm.models import build_model
    from xllm.lora_checkpoint import load_base_model_weights
    from xllm.modules.model_parallel import gather_from_model_parallel_region

    initialize_logger()
    setup_env()
    global_rank, _ = init_distributed_mode(model_parallel_size=args.tp, context_parallel_size=1, timeout=1800)
    base_cfg = json.loads((Path(args.base_model_dir) / "config.json").read_text())
    if base_cfg["model_parallel_size"] != args.tp:
        raise SystemExit(f"base converted for TP={base_cfg['model_parallel_size']}, run TP={args.tp}")
    cfg = ConfStore["k2moe-375B-a23B"]
    # Same overrides as examples/k2h-375b/train.sh; LoRA off.
    cfg.head_dim, cfg.rope_head_dim, cfg.rope_base = 128, 64, 10_000_000
    cfg.apply_attn_gate, cfg.qknorm, cfg.fused_block = False, False, False
    cfg.efficient_attn = args.attn
    cfg.moe_expert_backend = "te"
    cfg.vocab_size = base_cfg["model"]["vocab_size"]
    cfg.lora_rank = 0
    tokenizer = SimpleNamespace(bos_id=0, eos_id=1, pad_id=1, vocab_size=cfg.vocab_size)
    dp = get_data_parallel_world_size()
    model = build_model(cfg, dtype="bf16", fully_sharded_size=dp, fp32_reduce_scatter=True,
                        reshard_after_forward=True, forward_prefetch=False, tokenizer=tokenizer)
    load_base_model_weights(model, args.base_model_dir, global_rank, dp, True)
    model.eval()
    reference = torch.load(args.ref, weights_only=False)
    device = torch.device("cuda", torch.cuda.current_device())
    worst_gap, min_agree, rows = 0.0, 1.0, []
    for item in reference:
        ids = item["ids"].to(device)
        with torch.no_grad():
            logits = model(tokens=ids[None], multi_segments=False)[0]
            logits = gather_from_model_parallel_region(logits.contiguous())[0].float()
        token_lp, argmax = _metrics(logits, ids)
        ref_lp = item["token_lp"].to(device)
        gap = (token_lp.mean() - ref_lp.mean()).abs().item()
        agree = (argmax.cpu() == item["argmax"]).float().mean().item()
        max_tok = (token_lp - ref_lp).abs().max().item()
        rows.append((len(ids), -ref_lp.mean().item(), -token_lp.mean().item(), gap, agree, max_tok))
        worst_gap, min_agree = max(worst_gap, gap), min(min_agree, agree)
    if global_rank == 0:
        for n, hf_nll, x_nll, gap, agree, max_tok in rows:
            print(f"len={n} nll_hf={hf_nll:.4f} nll_xllm={x_nll:.4f} |gap|={gap:.4f} "
                  f"top1_agree={agree:.4f} max_tok|dlp|={max_tok:.3f}", flush=True)
        verdict = "PASS" if worst_gap < 0.02 and min_agree >= 0.95 else "FAIL"
        print(f"REAL_PARITY_{verdict} worst_gap={worst_gap:.4f} min_top1_agree={min_agree:.4f}", flush=True)
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("hf-ref")
    a.add_argument("--hf-dir", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("xllm")
    b.add_argument("--base-model-dir", required=True)
    b.add_argument("--ref", required=True)
    b.add_argument("--tp", type=int, default=8)
    b.add_argument("--attn", default="flash")
    args = parser.parse_args()
    {"hf-ref": hf_ref, "xllm": xllm_check}[args.cmd](args)


if __name__ == "__main__":
    main()
