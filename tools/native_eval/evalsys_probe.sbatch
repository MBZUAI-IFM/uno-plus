#!/usr/bin/env bash
# CPU-only probes: HF modelling code compatibility + eval-dataset reachability.
set -uo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"
OUT="${OUT:-$REPO/tools/native_eval/evalsys_out}"
TASKS_ROOT="${TASKS_ROOT:-$REPO/tools/native_eval/tasks}"
mkdir -p "$OUT"

echo "===== HF_SMOKE ====="
"$PY" "$REPO/tools/export/hf_smoke.py"
echo "HF_SMOKE_EXIT=$?"

echo "===== DATASET_PROBE ====="
"$PY" "$REPO/tools/native_eval/evalsys_dataset_probe.py" \
  --mode probe --out "$OUT/dataset_probe.json"
echo "DATASET_PROBE_EXIT=$?"

echo "===== DATASET_BUILD ====="
"$PY" "$REPO/tools/native_eval/evalsys_dataset_probe.py" \
  --mode build \
  --tasks-root "$TASKS_ROOT" \
  --out "$OUT/unused.json"
echo "DATASET_BUILD_EXIT=$?"
echo "PROBE_ALL_DONE"