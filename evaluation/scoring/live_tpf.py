"""Live TPF of runs (finished or in flight) from the generations so far: all tokens / all forwards, per benchmark and pooled.
usage: live_tpf.py [RUNS_ROOT] [--peek]"""
import glob
import json
import os
import sys

root = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs"))
if "--peek" in sys.argv:
    r = json.loads(next(l for f in sorted(glob.glob(f"{root}/*/*/generations.jsonl")) for l in open(f) if l.strip()))
    print("stats:", r["stats"]); print("raw:", r["raw_sglang_decode_stats"]); print("tokens:", r["output_token_count"]); sys.exit()
BENCH = ["aime24", "aime25", "aime26", "gpqa", "gpqa_diamond", "gsm8k", "humaneval", "ifeval", "lcbv6", "math500", "mbpp", "mmlu_pro"]   # absent ones print "-"
print(f"{'run':20s} {'done':>6s} " + " ".join(f"{b[:7]:>7s}" for b in BENCH) + "  pooled")
for d in sorted(p for p in glob.glob(f"{root}/*") if os.path.exists(f"{p}/run_manifest.json")):
    cells, T, F, n = [], 0, 0, 0
    for b in BENCH:
        p = f"{d}/{b}/generations.jsonl"
        t = f = 0
        if os.path.exists(p):
            for line in open(p):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                s = r.get("stats") or {}
                t += s.get("accepts", r["output_token_count"]); f += s.get("forwards", 0); n += 1
        T += t; F += f
        cells.append(f"{t / f:7.3f}" if f else f"{'-':>7s}")
    name = os.path.basename(d).removeprefix("pool-")
    print(f"{name:20s} {n:6d} " + " ".join(cells) + f"  {T / F:.3f}" if F else f"{name:20s} {n:6d}")
