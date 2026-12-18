#!/usr/bin/env bash
# Grade the benchmarks of a run directory.  usage: grade.sh [--partial] RUN_DIR [LOG_DIR]
#   default    every benchmark that has generations (the client calls this when a run finishes)
#   --partial  only the benchmarks whose generations are complete, so a run still in flight can be read
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
PARTIAL=0; [[ ${1:-} == --partial ]] && { PARTIAL=1; shift; }
RUN_DIR=${1:?usage: grade.sh [--partial] RUN_DIR [LOG_DIR]}; LOGS=${2:-$RUN_DIR}; mkdir -p "$LOGS"
export GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-$(( PARTIAL ? 32 : 64 ))}
# The grader dependencies (langdetect, nltk, math_verify) must be importable by GRADE_PY.
GRADE_PY=${GRADE_PY:-python3}
export NLTK_DATA=${NLTK_DATA:-$UNO_EVAL_ROOT/nltk_data}
export PYTHONPATH=${PYTHONPATH:-$UNO_REPO}
# The loop's stdin is the benchmark list, so every command inside reads </dev/null (a grader that reads stdin would
# otherwise swallow the remaining benchmarks); the script exits non-zero if any grader fails.
$GRADE_PY - "$RUN_DIR" "$PARTIAL" <<'PY' | { fail=0; while IFS=$'\t' read -r benchmark data; do
import json, sys
from pathlib import Path
run, partial = Path(sys.argv[1]), sys.argv[2] == "1"
m = json.load(open(run / "run_manifest.json"))
if not m.get("benchmarks"):
    print("manifest lists no benchmarks", file=sys.stderr); print("NONE\tINCOMPLETE")
for b in m.get("benchmarks") or []:
    path = run / b["name"] / "generations.jsonl"
    want = b["rows"] * m.get("num_samples", 1)   # rows counts problems; each problem has num_samples generations
    ids = [json.loads(line).get("id") for line in path.open() if line.strip()] if path.exists() else []
    # complete = exactly `want` distinct generation ids (duplicated or missing samples are not complete)
    done = len(ids) if len(set(ids)) == len(ids) and None not in ids else -1
    if not partial:
        if done != want:   # a full grading run needs every generation exactly once
            print(f"incomplete: {b['name']} has {done} of {want} generations", file=sys.stderr)
            print(f'{b["name"]}\tINCOMPLETE')
            continue
        print(f'{b["name"]}\t{b["data"]}')
        continue
    from evaluation.suite import _aggregate_rows, _load_records, _write_json
    if done == want:
        summary = path.with_name("generation_summary.json")
        if not summary.exists():  # the suite writes it only once every benchmark has finished
            _write_json(summary, {"benchmark": b["name"], "task": b["task"], "data": b["data"], "output": str(path),
                                  "num_problems": b["rows"], **_aggregate_rows(_load_records(path))})
        print(f'{b["name"]}\t{b["data"]}')
PY
  d=$RUN_DIR/$benchmark
  [[ $data == INCOMPLETE ]] && { echo "incomplete generations for $benchmark"; fail=1; continue; }
  [[ -s $d/generations.jsonl ]] || { echo "no generations for $benchmark"; (( PARTIAL )) || fail=1; continue; }
  $GRADE_PY -m evaluation.score_generations --benchmark "$benchmark" --data "$data" \
    --generations "$d/generations.jsonl" --grades "$d/grades.jsonl" --scores "$d/scores.json" \
    --generation-summary "$d/generation_summary.json" --grader-num-processes "$GRADER_NUM_PROCESSES" \
    < /dev/null > "$LOGS/grade-$benchmark.out" 2> "$LOGS/grade-$benchmark.err"
  rc=$?; echo "graded $benchmark rc=$rc"; [[ $rc == 0 ]] || fail=1
done; exit $fail; }
