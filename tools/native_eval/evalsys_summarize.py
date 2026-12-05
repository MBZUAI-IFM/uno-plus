#!/usr/bin/env python3
"""Accuracy table from per-sample dumps under runs/eval-results/<label>/<dir>/eval_results/<task>-test.jsonl.

Uses the per-sample rows (not results.json), because replicated-dp jobs before
the entry fix crashed in gather_and_save_data *after* writing the gathered
jsonl but before results.json.  Rows are deduplicated by problem text (the
replicas each wrote a copy) and replica disagreement is reported.

NFE/token = batch NFEs / GENLEN: xllm/generation.py decodes to end_pos with no
early stop on EOS, and accepts the min match length over the batch.
usage: evalsys_summarize.py [root] [genlen]   (files are small, <2 MB each)
"""
import glob, json, os, sys
from collections import defaultdict

root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EVALSYS_RESULTS_ROOT", "runs/eval-results")
genlen = float(sys.argv[2]) if len(sys.argv) > 2 else 6144.0
print("| model | task | n | acc | acc_lenient | finished% | boxed% | mean gen tok | NFE/token | replica disagree |")
print("|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{root}/*/*_win*_*/eval_results/*-test.jsonl")):
    label = f.split("/")[-4]
    task = f.split("/")[-1][: -len("-test.jsonl")]
    rows = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        rows[r["raw"]["problem"]].append(r)
    disagree = sum(len({json.dumps(x["metrics"].get("acc")) for x in v}) > 1 for v in rows.values())
    ms = [v[0]["metrics"] for v in rows.values()]
    avg = lambda k: (sum(m[k] for m in ms) / len(ms)) if ms and k in ms[0] else None
    fmt = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"
    nfe = avg("nfes")
    print(f"| {label} | {task} | {len(ms)} | {fmt(avg('acc'))} | {fmt(avg('acc_lenient'))} | "
          f"{fmt(avg('finished'))} | {fmt(avg('boxed'))} | {fmt(avg('gen_tokens'), 0)} | "
          f"{'-' if nfe is None else f'{nfe / genlen:.3f}'} | {disagree} |")
