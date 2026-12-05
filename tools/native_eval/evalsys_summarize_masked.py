#!/usr/bin/env python3
"""Table for masked-decoder evals: runs/eval-results-masked/<label>-<mode>/*/eval_results/<task>-test.jsonl.

Per (label, mode, task): n, acc (strict \\boxed), truncation % (no EOS within GENLEN),
tok/fwd (mean per sequence = generated tokens incl. EOS / forwards incl. prefill),
tok/fwd pooled (sum tokens / sum forwards), mean accepted drafts per verify (verified mode).
Rows are deduplicated by problem text.  Files are small (<5 MB).
usage: evalsys_summarize_masked.py [root]
"""
import glob, json, os, sys

root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EVALSYS_RESULTS_ROOT", "runs/eval-results-masked")
print("| model | mode | task | n | acc % | trunc % | tok/fwd (mean) | tok/fwd (pooled) | acc. drafts/verify |")
print("|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{root}/*/*_win*_*/eval_results/*-test.jsonl")):
    lm = f.split("/")[-4]
    label, mode = lm.rsplit("-", 1)
    task = f.split("/")[-1][: -len("-test.jsonl")]
    rows = {}
    for line in open(f):
        r = json.loads(line)
        rows.setdefault(r["raw"].get("problem") or r["raw"].get("question") or line, r)
    ms = [r["metrics"] for r in rows.values()]
    if not ms:
        continue
    if any("acc" not in m for m in ms):
        continue  # code tasks: pass@1 is scored offline by evalsys_score_code.py
    n = len(ms)
    acc = sum(m["acc"] for m in ms) / n
    trunc = 100.0 - sum(m["finished"] for m in ms) / n
    tpf = sum(m.get("tok_per_fwd", 0) for m in ms) / n
    pooled = (sum(m.get("tok_per_fwd", 0) * m.get("nfe_seq", 0) for m in ms)
              / max(sum(m.get("nfe_seq", 0) for m in ms), 1))
    ad = sum(m.get("mean_accepted_drafts", 0) for m in ms) / n
    print(f"| {label} | {mode} | {task} | {n} | {acc:.1f} | {trunc:.1f} | {tpf:.2f} | {pooled:.2f} | "
          f"{ad:.2f} |" if mode == "verified" else
          f"| {label} | {mode} | {task} | {n} | {acc:.1f} | {trunc:.1f} | {tpf:.2f} | {pooled:.2f} | - |")
