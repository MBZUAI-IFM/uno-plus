#!/usr/bin/env bash
# Short-GENLEN decode sanity: is garbage output a window>1 decoder problem or a model/load problem?
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$HERE/evalsys_eval.sbatch"
O="${OUTBASE:-$HOME/runs/eval-results/diag}"
for spec in "runs/eval-snapshots/checkpoint_0000108 1" "models/xllm/k2mova-36B-a4B-base-control 1" "runs/eval-snapshots/checkpoint_0000108 2" "models/xllm/k2mova-36B-a4B-base-control 2"; do
  set -- $spec
  CKPT="$HOME/$1" WINDOW=$2 GENLEN=256 BS=32 TASKS=aime24c WRITE_EVAL=true OUTROOT=$O/$(basename $1) bash "$S"
done
