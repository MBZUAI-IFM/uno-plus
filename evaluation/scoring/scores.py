"""Accuracy and TPF per benchmark of finished runs. usage: scores.py RUN [RUN ...]  (RUN as printed by eval.sh, e.g. k2h7b-b8)"""
import json
import os
import sys

R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
BENCH = ["aime26", "gpqa_diamond", "gsm8k", "humaneval", "ifeval", "math500", "mbpp", "mmlu_pro"]
for run in sys.argv[1:]:
    # Runs launched before the rename live under runs/pool-<RUN>/.
    base = f"{R}/{run}" if os.path.isdir(f"{R}/{run}") or not os.path.isdir(f"{R}/pool-{run}") else f"{R}/pool-{run}"
    print(f"== {os.path.basename(base)}")
    T = F = 0
    for b in BENCH:
        d = f"{base}/{b}"
        if not os.path.exists(f"{d}/scores.json"):
            print(f"  {b:13s} not graded"); continue
        s = json.load(open(f"{d}/scores.json")); n = s["num_generations"]; acc = s["accuracy"]
        t = f = trunc = 0
        for line in open(f"{d}/generations.jsonl"):
            r = json.loads(line); st = r.get("stats") or {}
            t += st.get("accepts", r["output_token_count"]); f += st.get("forwards", 0); trunc += r["finish_reason"] == "length"
        T += t; F += f
        # A benchmark can carry no forward counts (an engine that reports none,
        # or a run graded before the counters existed); that is a dash, not a crash.
        tpf = f"{t / f:.3f}" if f else "-"
        print(f"  {b:13s} n={n:5d} acc={100 * acc:5.1f}±{100 * (acc * (1 - acc) / n) ** 0.5:3.1f} trunc={trunc:3d} tok/gen={t / n:7.0f} TPF={tpf}")
    print(f"  overall TPF={T / F:.3f}" if F else "  overall TPF=-")
