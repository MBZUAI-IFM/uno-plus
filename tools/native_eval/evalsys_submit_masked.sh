#!/usr/bin/env bash
# Masked-decoder eval of ONE checkpoint in ONE mode: one 1-node job that runs
# all tasks sequentially (default aime24c,aime25c,math500c), greedy, GENLEN 6144,
# dp-split (EVALSYS_REPLICATE=0; the masked decode loop is collectively synced).
# usage: evalsys_submit_masked.sh <ckpt_dir> <label> <mode: ar|verified|unverified>
#   env: GENLEN (6144) BS (per-dp-rank batch, 64) TASKS TIME (16:00:00) OUTBASE DEP (afterany:jobid)
set -euo pipefail
CKPT="$1"; LABEL="$2"; MODE="$3"
[ -f "$CKPT/config.json" ] || { echo "no config.json in $CKPT" >&2; exit 1; }
GENLEN="${GENLEN:-6144}"; BS="${BS:-64}"; TIME="${TIME:-16:00:00}"
TASKS="${TASKS:-aime24c,aime25c,math500c}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTBASE="${OUTBASE:-$HOME/runs/eval-results-masked}"
OUT="$OUTBASE/$LABEL-$MODE"; mkdir -p "$OUT/logs"
extra=(); [ -n "${DEP:-}" ] && extra=(--dependency="$DEP")
CKPT="$CKPT" TASKS="$TASKS" BS="$BS" WINDOW=1 GENLEN="$GENLEN" OUTROOT="$OUT" WRITE_EVAL=true \
EVALSYS_DECODE_MODE="$MODE" EVALSYS_REPLICATE=0 \
sbatch --job-name=mova-eval-masked --partition=main --account=arch --qos=arch \
  --nodes=1 --ntasks-per-node=8 --gpus-per-node=8 --cpus-per-task=8 --mem=768G \
  --time="$TIME" --signal=SIGTERM@60 --parsable --export=ALL "${extra[@]}" \
  --output="$OUT/logs/%j.log" "$HERE/evalsys_eval.sbatch"
