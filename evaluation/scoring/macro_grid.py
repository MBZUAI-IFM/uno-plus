"""Macro accuracy (mean of 8 benchmark accuracies) and macro TPF (mean of 8 per-benchmark TPFs) per run. usage: macro_grid.py RUN..."""
import os
import json, sys
R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
BENCH = ["aime26", "gpqa_diamond", "gsm8k", "humaneval", "ifeval", "math500", "mbpp", "mmlu_pro"]
for run in sys.argv[1:]:
    accs, tpfs = [], []
    for b in BENCH:
        # One directory per run; older one-benchmark-per-job runs used <run>-<benchmark>/<benchmark>.
        d = f"{R}/{run}/{b}" if os.path.isdir(f"{R}/{run}/{b}") or not os.path.isdir(f"{R}/{run}-{b}/{b}") else f"{R}/{run}-{b}/{b}"
        # The macro numbers are a mean over all eight benchmarks, so a run that is
        # missing one has no macro score; say which one instead of raising.
        if not os.path.exists(f"{d}/scores.json"):
            sys.exit(f"{run}: {b} is not graded ({d}/scores.json); the macro mean needs all 8")
        accs.append(100 * json.load(open(f"{d}/scores.json"))["accuracy"])
        t = f = 0
        for line in open(f"{d}/generations.jsonl"):
            r = json.loads(line); st = r.get("stats") or {}
            t += st.get("accepts", r["output_token_count"]); f += st.get("forwards", 0) or r["output_token_count"]
        tpfs.append(t / f)
    print(run, f"acc={sum(accs) / 8:.2f}", f"tpf={sum(tpfs) / 8:.3f}")
