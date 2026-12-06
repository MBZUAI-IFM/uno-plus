#!/usr/bin/env bash
#SBATCH --job-name=mova-export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=12:00:00
# DCP -> HF export for a MoVA + LoRA checkpoint, with numeric round-trip checks.
# CPU-only (host RAM heavy: one layer's worth at a time), so --mem=0.
# Submit from the repository root (or set MOVA_SRC), passing account/partition:
#   CKPT=<run>/checkpoints/checkpoint_0009375 OUT=<hf export dir> \
#   SOURCE_HF_DIR=<HF K2-Horizon-MoVA-36B-A4B> [BASE_DIR=<xLLM base>] \
#     sbatch --account=... --partition=... scripts/export/export_mova.sbatch
set -euo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"

CKPT="${CKPT:?Set CKPT to a checkpoint_XXXXXX directory}"
OUT="${OUT:?Set OUT to target HF export directory}"
MODE="${MODE:-both}"
DTYPE="${DTYPE:-bfloat16}"
VERIFY="${VERIFY:-0,3,24,47}"
SOURCE_HF_DIR="${SOURCE_HF_DIR:?Set SOURCE_HF_DIR to the HF K2-Horizon-MoVA-36B-A4B directory}"
# Only consulted when $CKPT is LoRA-only (save_base_weights=false). When unset, the
# exporter uses the base_model_dir recorded in the run's config.json.
BASE_ARGS=()
[[ -n "${BASE_DIR:-}" ]] && BASE_ARGS=(--base_model_dir "$BASE_DIR")

echo "EXPORT_JOB ckpt=$CKPT out=$OUT mode=$MODE dtype=$DTYPE verify=$VERIFY base_dir=${BASE_DIR:-<from run config>}"
"$PY" "$REPO/xllm/bridges/mova/export_mova_dcp_to_hf.py" \
  --checkpoint-dir "$CKPT" \
  --output-dir "$OUT" \
  --source-hf-dir "$SOURCE_HF_DIR" \
  "${BASE_ARGS[@]}" \
  --mode "$MODE" --save-dtype "$DTYPE" --verify-layers "$VERIFY" \
  --overwrite
echo "EXPORT_JOB_DONE rc=$?"