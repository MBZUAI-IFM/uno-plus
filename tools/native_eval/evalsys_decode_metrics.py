#!/usr/bin/env python3
"""Surface the decode-side metrics the trainer already emits, next to accuracy.

Accuracy alone cannot show that a *parallel block-diffusion* objective is
working, because the LoRA barely moves EM in 30 steps.  The signal is in
`metrics.train.jsonl`:

  accept_proxy_pos_<k>   For a noisy token at offset k inside the current block,
                         the maximal-coupling acceptance probability
                         ``sum_v min(p_v, q_v) = 1 - 0.5*L1(p, q)`` against the
                         teacher.  k = 0 is the first (easiest) position.
                         These are per-position acceptance *probabilities*
                         (0..1); their mean over k is a mean acceptance rate,
                         not tokens-per-forward (that would need the chained
                         product over positions, plus the bonus token).
                         Emitted by
                         `train_mova_xllm_lora_sharded.py:542-586`.
  loss / tv_loss         block-diffusion objective health.
  wps, step_time         throughput.

`recall_at_16` is NOT emitted by the MoVA trainer -- grep the repo: it exists
only in the BBQ lineage (`train_bbq_xllm_lora_sharded.py:1828,2643`).  This
script says so explicitly rather than leaving a silent gap.

Also folds in any `metrics.eval.jsonl` rows so a single table has accuracy
(`task/<name>/{em,acc}`) and decode rate (`task/<name>/nfes`,
`tokens/nfe`) side by side.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1, help="subsample train rows")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    train = load_jsonl(args.dump_dir / "metrics.train.jsonl")
    de_dup = []
    seen = set()
    for r in reversed(train):          # a restart re-logs a step; keep the last write
        step = r.get("step")
        if step in seen:
            continue
        seen.add(step)
        de_dup.append(r)
    de_dup.sort(key=lambda r: r.get("step", 0))
    train = de_dup

    print(f"# run: {args.dump_dir}")
    print(f"# train steps: {len(train)}"
          + (f"  (last step {train[-1]['step']})" if train else ""))
    if not train:
        raise SystemExit("no metrics.train.jsonl rows")

    # keep the *suffix* so one format string works for both the header and the
    # row lookup
    pos_keys = sorted(
        {k.rsplit("_", 1)[1] for r in train for k in r
         if k.startswith("accept_proxy_pos_") and k.rsplit("_", 1)[1].isdigit()},
        key=int,
    )
    if pos_keys:
        print(f"# accept_proxy positions present: {pos_keys}"
              f"  (block_size={train[-1].get('block_size')})")
    print(f"# recall_at_16 present in MoVA metrics.train.jsonl: "
          f"{any('recall_at_16' in r for r in train)}"
          "   (that metric lives only in the BBQ trainer lineage)")

    hdr = ["step", "block_size"] + ["accept_proxy_pos_" + k for k in pos_keys] \
        + ["accept_proxy_mean", "loss", "gnorm", "wps"]
    print("\t".join(hdr))
    rows_out = []
    for r in train:
        vals = [r.get("accept_proxy_pos_" + k) for k in pos_keys]  # suffixes
        finite = [v for v in vals if isinstance(v, (int, float))]
        row = {
            "step": r.get("step"),
            "block_size": r.get("block_size"),
            "accept_proxy_mean": mean(finite) if finite else None,
            "loss": r.get("loss"),
            "gnorm": r.get("gnorm"),
            "wps": r.get("wps"),
            **{"accept_proxy_pos_" + k: r.get("accept_proxy_pos_" + k)
               for k in pos_keys},
        }
        rows_out.append(row)
        print("\t".join(
            f"{row[h]:.6g}" if isinstance(row[h], float) else str(row[h])
            for h in hdr))

    if pos_keys:
        first, last = rows_out[0], rows_out[-1]
        print("\n# accept_proxy delta (first -> last logged step)")
        for k in hdr[2:6] + ["accept_proxy_mean"]:
            a, b = first.get(k), last.get(k)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                print(f"#   {k:26s} {a:.4f} -> {b:.4f}   ({b - a:+.4f})")
        print(f"# mean per-position acceptance probability at last step "
              f"(mean accept_proxy over positions; not tokens/forward) = "
              f"{last.get('accept_proxy_mean')}")

    ev = load_jsonl(args.dump_dir / "metrics.eval.jsonl")
    if ev:
        print("\n# metrics.eval.jsonl")
        for r in ev:
            print("#", json.dumps(r, sort_keys=True))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(
            {"train": rows_out, "eval": ev,
             "accept_proxy_positions": pos_keys}, indent=1) + "\n")
        print(f"\n# wrote {args.json_out}")


if __name__ == "__main__":
    main()