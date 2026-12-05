#!/usr/bin/env bash
# Dump DCP metadata for a MoVA LoRA checkpoint (CPU only, no GPU).
set -euo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"
CKPT="${1:?Pass checkpoint directory as arg 1}"
OUT="${2:-$REPO/tools/native_eval/evalsys_out/dcp_meta_tp00.json}"
"$PY" "$REPO/tools/native_eval/evalsys_dcp_meta.py" \
  --checkpoint-dir "$CKPT" --tp 0 --out "$OUT"
"$PY" "$REPO/tools/native_eval/evalsys_dcp_meta.py" \
  --checkpoint-dir "$CKPT" --tp 1 \
  --out "${OUT%.json}_tp01.json" | tail -20