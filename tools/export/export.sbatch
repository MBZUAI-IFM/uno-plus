#!/usr/bin/env bash
# DCP -> HF export for a MoVA + LoRA checkpoint, with numeric round-trip checks.
# CPU-only (host RAM heavy: one layer's worth at a time), so --mem=0.
set -euo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"

CKPT="${CKPT:?Set CKPT to a checkpoint_XXXXXX directory}"
OUT="${OUT:?Set OUT to target HF export directory}"
MODE="${MODE:-both}"
DTYPE="${DTYPE:-bfloat16}"
VERIFY="${VERIFY:-0,3,24,47}"
# Only consulted when $CKPT is LoRA-only (save_base_weights=false). Ignored --
# and the script says so -- when the checkpoint carries the frozen base itself.
BASE_DIR="${BASE_DIR:-$HOME/models/xllm/k2mova-36B-a4B}"
SOURCE_HF_DIR="${SOURCE_HF_DIR:-$HOME/models/hf/K2-Horizon-MoVA-36B-A4B}"

echo "EXPORT_JOB ckpt=$CKPT out=$OUT mode=$MODE dtype=$DTYPE verify=$VERIFY base_dir=$BASE_DIR"
"$PY" "$REPO/tools/export/export_mova_dcp_to_hf.py" \
  --checkpoint-dir "$CKPT" \
  --output-dir "$OUT" \
  --source-hf-dir "$SOURCE_HF_DIR" \
  --base_model_dir "$BASE_DIR" \
  --mode "$MODE" --save-dtype "$DTYPE" --verify-layers "$VERIFY" \
  --overwrite
echo "EXPORT_JOB_DONE rc=$?"