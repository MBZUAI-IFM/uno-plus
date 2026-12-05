#!/usr/bin/env bash
# Submit the standard math eval for ONE checkpoint dir (full base+LoRA, or the
# LoRA-off base control).  Three 1-node jobs: AIME24c, AIME25c, Math-500c seeded
# 200 subset (ONLY="..." to pick).  Identical decoding for every model (greedy, WINDOW, GENLEN).
# usage: evalsys_submit_math.sh <ckpt_dir> <label>
#   env: WINDOW (2) GENLEN (6144) OUTBASE (runs/eval-results) TIME (12:00:00)
set -euo pipefail
CKPT="$1"; LABEL="$2"
[ -f "$CKPT/config.json" ] || { echo "no config.json in $CKPT" >&2; exit 1; }
WINDOW="${WINDOW:-2}"; GENLEN="${GENLEN:-6144}"; TIME="${TIME:-12:00:00}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTBASE="${OUTBASE:-$HOME/runs/eval-results}"
OUT="$OUTBASE/$LABEL"; mkdir -p "$OUT/logs"
SB="$HERE/evalsys_eval.sbatch"
common=(--job-name=mova-eval-math --partition=main --account=arch --qos=arch
        --nodes=1 --ntasks-per-node=8 --gpus-per-node=8 --cpus-per-task=8
        --mem=768G --time="$TIME" --signal=SIGTERM@60 --parsable)
# Pass knobs through the environment (--export=ALL), NOT an --export=K=V list:
# sbatch splits that list on commas, so TASKS=a,b silently became TASKS=a.
submit() { # tasks bs
  CKPT="$CKPT" TASKS="$1" BS="$2" WINDOW="$WINDOW" GENLEN="$GENLEN" OUTROOT="$OUT" \
  WRITE_EVAL=true sbatch "${common[@]}" --export=ALL \
    --output="$OUT/logs/%j_${1//,/_}.log" "$SB"
}
ONLY="${ONLY:-aime24c aime25c math500c_s200}"   # one job per task, run in parallel
for t in $ONLY; do
  case "$t" in math*) bs=50 ;; *) bs=32 ;; esac
  echo "$LABEL task=$t job=$(submit "$t" "$bs") ckpt=$CKPT out=$OUT"
done
