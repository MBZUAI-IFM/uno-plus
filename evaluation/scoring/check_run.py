"""Integrity check of a finished UNO/AR pair of one setting (pure standard library).

usage: python evaluation/scoring/check_run.py RUNS_ROOT SETTING [BLOCK=8]
Checks, per benchmark: every id exactly once and as many as the manifest says, the same ids and prompt lengths
in the UNO and the AR run, token budget respected, finish reasons consistent, decode statistics consistent
(AR: one forward per token; UNO: two forwards per cycle, at most BLOCK+1 tokens per cycle), and one grade per
generation.
"""

import json
import sys
from pathlib import Path


def rows(path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root, setting = Path(sys.argv[1]), sys.argv[2]
    block = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    runs = {mode: root / f"full-{setting}-{mode}" for mode in ("uno", "ar")}
    manifests = {mode: json.loads((run / "run_manifest.json").read_text()) for mode, run in runs.items()}
    failures = []

    def check(name, ok, detail=""):
        if not ok:
            failures.append(f"{name}: {detail}")

    same_sampling = manifests["uno"]["sampling"] == manifests["ar"]["sampling"]
    check("same sampling settings in both manifests", same_sampling)
    totals = {"uno": 0, "ar": 0}
    for bench in manifests["uno"]["benchmarks"]:
        name, expect = bench["name"], bench["rows"]
        data = {}
        for mode, run in runs.items():
            ids, prompts = [], {}
            for r in rows(run / name / "generations.jsonl"):
                ids.append(r["id"])
                prompts[r["id"]] = r["prompt_token_count"]
                budget, out = r["resolved_max_tokens"], r["output_token_count"]
                check(f"{mode}/{name} budget", out <= budget, f"{r['id']}: {out} > {budget}")
                finish = str(r["finish_reason"])
                check(f"{mode}/{name} finish reason", "stop" in finish or "length" in finish or "context" in finish, finish)
                if "length" in finish:
                    check(f"{mode}/{name} length-stop at the budget", out >= budget - 1, f"{r['id']}: {out} of {budget}")
                st = r["stats"]
                if mode == "ar":
                    check(f"ar/{name} one forward per token", st["forwards"] == out == st["accepts"], f"{r['id']} {st}")
                else:
                    check(f"uno/{name} accepts == tokens", st["accepts"] == out, f"{r['id']} {st}")
                    check(f"uno/{name} forwards are draft+verify pairs", st["forwards"] % 2 == 0, f"{r['id']} {st}")
                    if st["forwards"]:
                        # a cycle commits the seed row's token, up to BLOCK-1 accepted draft tokens and one
                        # verified token: at most BLOCK+1; the prefill adds one more token overall
                        check(f"uno/{name} at most {block + 1} tokens per cycle (+1 prefill token)",
                              out <= (st["forwards"] // 2) * (block + 1) + 1, f"{r['id']} {st}")
            check(f"{mode}/{name} no duplicate ids", len(ids) == len(set(ids)), f"{len(ids)} vs {len(set(ids))}")
            check(f"{mode}/{name} count == manifest", len(ids) == expect, f"{len(ids)} vs {expect}")
            grades = [r.get("id", r.get("row")) for r in rows(run / name / "grades.jsonl")]
            check(f"{mode}/{name} one grade per generation", len(grades) == len(ids), f"{len(grades)} vs {len(ids)}")
            data[mode] = prompts
            totals[mode] += len(ids)
        check(f"{name} same ids in UNO and AR", data["uno"].keys() == data["ar"].keys())
        diff = [i for i in data["uno"] if data["ar"].get(i) != data["uno"][i]]
        check(f"{name} same prompt length for every id", not diff, f"{len(diff)} differ, e.g. {diff[:3]}")
        print(f"checked {name}: {expect} rows per run", flush=True)
    print(f"generations checked: UNO {totals['uno']}, AR {totals['ar']}")
    if failures:
        print(f"FAILED ({len(failures)}):")
        print("\n".join(failures[:40]))
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
