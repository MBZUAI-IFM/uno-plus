"""Summarise a finished pair of runs (UNO vs AR) of one setting: accuracy, TPF, tokens, truncation.

usage: python evaluation/scoring/summarize.py RUNS_ROOT SETTING   (reads RUNS_ROOT/full-SETTING-{uno,ar}, writes summary-SETTING.md)
Pure standard library.
"""

import json
import math
import sys
from pathlib import Path

BENCHMARKS = ["gsm8k", "math500", "aime24", "aime25", "aime26", "humaneval", "mbpp", "lcbv6", "gpqa",
              "gpqa_diamond", "mmlu", "mmlu_pro", "arc_c", "ifeval"]


def read(run, name):
    d = run / name
    try:
        scores = json.loads((d / "scores.json").read_text())
        summary = json.loads((d / "generation_summary.json").read_text())
    except FileNotFoundError:
        return None
    n = trunc = tokens = 0
    for line in (d / "generations.jsonl").open():
        row = json.loads(line)
        n += 1
        tokens += int(row.get("output_token_count", 0))
        trunc += "length" in str(row.get("finish_reason"))
    return {"acc": float(scores["accuracy"]), "n": n, "tokens": tokens / n, "trunc": trunc / n,
            "tpf": summary.get("decoder_tokens_per_sequence_forward")}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root, setting = Path(sys.argv[1]), sys.argv[2]
    uno, ar = root / f"full-{setting}-uno", root / f"full-{setting}-ar"
    lines = [f"## {setting}: UNO vs AR (T=1.0, top_p=0.95, top_k=0, 1 sample per problem, max 131072 tokens)\n",
             "| benchmark | n | AR acc | UNO acc | UNO-AR (±SE) | z | AR trunc | UNO trunc | AR tok/gen | UNO tok/gen | UNO TPF | UNO AL |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in BENCHMARKS:
        a, u = read(ar, b), read(uno, b)
        if u is not None and a is None:  # AR still running: UNO alone
            lines.append(f"| {b} | {u['n']} | (AR not finished) | {100 * u['acc']:.1f} | | | | {100 * u['trunc']:.1f}% | | {u['tokens']:.0f} | "
                         f"{u['tpf']:.2f} | {2 * u['tpf']:.2f} |")
            continue
        if a is None or u is None:
            lines.append(f"| {b} | - | not finished | | | | | | | | | |")
            continue
        se = math.sqrt(a["acc"] * (1 - a["acc"]) / a["n"] + u["acc"] * (1 - u["acc"]) / u["n"])
        d = u["acc"] - a["acc"]
        z = d / se if se > 0 else 0.0
        lines.append(f"| {b} | {a['n']} | {100 * a['acc']:.1f} | {100 * u['acc']:.1f} | {100 * d:+.1f}±{100 * se:.1f} | {z:+.1f} | "
                     f"{100 * a['trunc']:.1f}% | {100 * u['trunc']:.1f}% | {a['tokens']:.0f} | {u['tokens']:.0f} | "
                     f"{u['tpf']:.2f} | {2 * u['tpf']:.2f} |")
    for name, run in (("UNO", uno), ("AR", ar)):
        try:
            s = json.loads((run / "suite_generation_summary.json").read_text())
            lines.append(f"\n{name}: {s['invocation_num_generations']} generations, {s['generation_invocation_output_tokens'] / 1e6:.1f}M tokens, "
                         f"{s['generation_invocation_elapsed_seconds'] / 3600:.2f} h, "
                         f"{s['generation_invocation_output_tokens_per_second_per_gpu']:.0f} tok/s/GPU, suite TPF {s['decoder_tokens_per_sequence_forward']:.3f}")
        except FileNotFoundError:
            pass
    out = "\n".join(lines) + "\n"
    (root / f"summary-{setting}.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
