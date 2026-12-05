import os
import json, os, sys
R = os.path.join(os.environ.get("UNO_EVAL_ROOT", os.getcwd()), "runs")
BENCH = ["aime26", "gpqa_diamond", "gsm8k", "humaneval", "ifeval", "math500", "mbpp", "mmlu_pro"]
for run in sys.argv[1:]:
    T = F = 0; accs = []
    for b in BENCH:
        d = f"{R}/{run}-{b}/{b}"
        accs.append(100 * json.load(open(f"{d}/scores.json"))["accuracy"] if os.path.exists(f"{d}/scores.json") else float("nan"))
        for line in open(f"{d}/generations.jsonl"):
            st = json.loads(line).get("stats") or {}; T += st.get("accepts", 0); F += st.get("forwards", 0)
    print(run, " ".join(f"{a:.1f}" for a in accs), f"TPF={T / F:.3f}")
