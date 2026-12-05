#!/usr/bin/env bash
# Grade every benchmark of a run directory with the (copied) nano graders. usage: grade_run.sh RUN_DIR LOG_DIR
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
RUN_DIR=$1; LOGS=${2:-$RUN_DIR}
export GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-64}
# The grading env (a copy of nano's grading venv) has the grader dependencies (langdetect, nltk, math_verify) that the client env lacks
GRADE_PY=${GRADE_PY:-python3}
export NLTK_DATA=${NLTK_DATA:-$UNO_EVAL_ROOT/nltk_data}
export PYTHONPATH=${PYTHONPATH:-$UNO_REPO}
$GRADE_PY - "$RUN_DIR/run_manifest.json" <<'PY' | while IFS=$'\t' read -r benchmark data; do
import json, sys
for b in json.load(open(sys.argv[1]))["benchmarks"]:
    print(f'{b["name"]}\t{b["data"]}')
PY
  d=$RUN_DIR/$benchmark
  [[ -s $d/generations.jsonl ]] || { echo "skip $benchmark (no generations)"; continue; }
  $GRADE_PY -m evaluation.score_generations --benchmark "$benchmark" --data "$data" \
    --generations "$d/generations.jsonl" --grades "$d/grades.jsonl" --scores "$d/scores.json" \
    --generation-summary "$d/generation_summary.json" --grader-num-processes "$GRADER_NUM_PROCESSES" \
    > "$LOGS/grade-$benchmark.out" 2> "$LOGS/grade-$benchmark.err"
  echo "graded $benchmark rc=$?"
done
