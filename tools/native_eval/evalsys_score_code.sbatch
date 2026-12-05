#!/usr/bin/env bash
#SBATCH --job-name=mova-eval-score-code
#SBATCH --partition=cpuonly
#SBATCH --account=arch
#SBATCH --qos=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=SIGTERM@60
# Offline pass@1 for humanevalc/mbppc generations: xllm.eval.utils.is_valid_code
# (reliability_guard, not a sandbox) runs model-written code here, isolated from
# the GPU jobs, inside this job's 64G cgroup, in a scratch cwd.
set -euo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"
cd "$(mktemp -d /tmp/codescore.XXXXXX)"
export PYTHONPATH="$REPO:$REPO/tools/native_eval${PYTHONPATH:+:$PYTHONPATH}"
"$PY" "$REPO/tools/native_eval/evalsys_score_code.py" "${1:-$HOME/runs/eval-results-masked}"
