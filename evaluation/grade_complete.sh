#!/usr/bin/env bash
# Grade only the benchmarks of a (still running) run whose generations are all there. usage: grade_complete.sh RUN_DIR LOG_DIR
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
RUN_DIR=$1; LOGS=${2:-$RUN_DIR}; mkdir -p "$LOGS"
export GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-32}
GRADE_PY=${GRADE_PY:-python3}
export NLTK_DATA=${NLTK_DATA:-$UNO_EVAL_ROOT/nltk_data}
export PYTHONPATH=${PYTHONPATH:-$UNO_REPO}
$GRADE_PY - "$RUN_DIR" <<'PY' | while IFS=$'\t' read -r benchmark data; do
import json, sys
from pathlib import Path
from evaluation.suite import _aggregate_rows, _load_records, _write_json
run = Path(sys.argv[1])
for b in json.load(open(run / "run_manifest.json"))["benchmarks"]:
    path = run / b["name"] / "generations.jsonl"
    done = sum(1 for line in path.open() if line.strip()) if path.exists() else 0
    if done == b["rows"]:
        summary = path.with_name("generation_summary.json")
        if not summary.exists():  # the suite writes it only once every benchmark has finished
            _write_json(summary, {"benchmark": b["name"], "task": b["task"], "data": b["data"], "output": str(path),
                                  "num_problems": b["rows"], **_aggregate_rows(_load_records(path))})
        print(f'{b["name"]}\t{b["data"]}')
PY
  d=$RUN_DIR/$benchmark
  $GRADE_PY -m evaluation.score_generations --benchmark "$benchmark" --data "$data" \
    --generations "$d/generations.jsonl" --grades "$d/grades.jsonl" --scores "$d/scores.json" \
    --generation-summary "$d/generation_summary.json" --grader-num-processes "$GRADER_NUM_PROCESSES" \
    > "$LOGS/grade-$benchmark.out" 2> "$LOGS/grade-$benchmark.err"
  echo "graded $benchmark rc=$?"
done
