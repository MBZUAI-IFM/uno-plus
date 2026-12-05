#!/usr/bin/env python3
"""Offline pass@1 for humanevalc / mbppc generations (CPU only; run inside a Slurm cpuonly job).

Uses xllm.eval.utils.is_valid_code UNCHANGED (subprocess + reliability_guard + 5 s timeout,
the same call/timeout as xllm's HumanEvalTask/MBPPTask).  Writes <jsonl>.scored.json next to
each input with per-sample pass and a summary; prints a table.
usage: evalsys_score_code.py [root]   (root default runs/eval-results-masked)
"""
import glob, json, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from evalsys_code_tasks import build_program, extract_code, STOP  # noqa: E402  (import first: avoids xllm.eval circular import)
from xllm.eval.utils import is_valid_code  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EVALSYS_RESULTS_ROOT", "runs/eval-results-masked")
print("| model | mode | task | n | pass@1 | has_code % | trunc (no EOS/im_end) % | tok/fwd | tok/fwd@stop |")
print("|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{root}/*/*_win*_*/eval_results/*-test.jsonl")):
    task = os.path.basename(f)[: -len("-test.jsonl")]
    if not task.startswith(("humanevalc", "mbppc")):
        continue
    label, mode = f.split("/")[-4].rsplit("-", 1)
    rows = {}
    for line in open(f):
        r = json.loads(line)
        rows.setdefault(str(r["raw"]["task_id"]), r)
    res, npass, ncode, ntr, tpf, st, sf = {}, 0, 0, 0, 0.0, 0, 0
    for tid, r in rows.items():
        g, m = r["generation"], r["metrics"]
        code, test = build_program(task, r["raw"], g)
        ok = bool(extract_code(g)) and is_valid_code(code=code, test=test, timeout=5)
        res[tid] = ok
        npass += ok
        ncode += bool(extract_code(g))
        ntr += not (m["finished"] > 0 or STOP in g)
        tpf += m.get("tok_per_fwd", 0)
        st += m.get("tok_to_stop", 0); sf += m.get("nfe_to_stop", 0)
    n = len(rows)
    json.dump({"pass": res, "pass_at_1": 100 * npass / n, "n": n}, open(f + ".scored.json", "w"))
    print(f"| {label} | {mode} | {task} | {n} | {100 * npass / n:.1f} | {100 * ncode / n:.1f} | "
          f"{100 * ntr / n:.1f} | {tpf / n:.2f} | {(st / sf if sf else 0):.2f} |", flush=True)
