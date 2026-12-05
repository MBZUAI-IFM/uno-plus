#!/usr/bin/env bash
# Build the xLLM task JSONLs from public HF datasets (CPU only, network).
set -uo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"
TASKS_ROOT="${TASKS_ROOT:-$REPO/tools/native_eval/tasks}"
"$PY" "$REPO/tools/native_eval/evalsys_dataset_probe.py" \
  --mode build --tasks-root "$TASKS_ROOT"
echo "BUILD_EXIT=$?"
for d in "$TASKS_ROOT"/*/; do
  [ -f "$d/test.jsonl" ] && echo "TASK $(basename "$d") rows=$(wc -l < "$d/test.jsonl")"
done
echo "BUILD_ALL_DONE"