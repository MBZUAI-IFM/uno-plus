#!/usr/bin/env bash
# Watch a training run's checkpoint dir and submit one native eval per new
# checkpoint, without touching the training job.
#
# Why a watcher instead of the trainer's in-loop eval
# ---------------------------------------------------
#   * `train_mova_xllm_lora_sharded.py:2594` calls `checkpointer.wait_for_all()`
#     before every in-loop eval, so the trainer stalls until the checkpoint is
#     fully flushed even in "async" mode.
#   * the sync path (`async_eval_ngpus <= 0`) runs `run_all_evals` inside the
#     training process group: it needs all 32 ranks, blocks training for the
#     whole eval, and flips `model.eval()`/`model.train()` on a live
#     layerwise-activation-checkpoint MoVA model.
#   * `launch_async_eval` submits through submitit with
#     `slurm_job_name = f"{dump_dir_name}_eval{step}"` (xllm/eval/launch_eval.py:126),
#     which is not an allowed job name here.
# A watcher touches none of that: it only reads the dump dir.
#
# Completion signal
# -----------------
# `xllm/checkpointing.py:322` writes `checkpoint_NNNNNNN/config.json` from
# rank 0 *after* the barrier that confirms every rank finished `dist_ckpt.save`.
# That file appearing is therefore the authoritative "checkpoint is complete"
# marker, and it is also exactly what `eval.py` needs to rebuild the config.
#
# Retention race
# --------------
# `keep_n_last_checkpoints` (3 here) `shutil.rmtree`s older checkpoints.  So the
# watcher (a) hardlinks the model shards into a claim dir the moment a
# checkpoint completes, which is free on the same filesystem and immune to
# retention, and (b) skips steps it has already seen.
#
# Usage:  evalsys_watch.sbatch   (env: DUMP_DIR, TASKS, NGPUS, ...)
set -uo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"

DUMP_DIR="${DUMP_DIR:?set DUMP_DIR to the training dump_dir}"
TASKS="${TASKS:-aime24}"
NGPUS="${NGPUS:-8}"
WINDOW="${WINDOW:-2}"
GENLEN="${GENLEN:-1024}"
BS="${BS:-32}"
POLL="${POLL:-120}"
MAX_WAIT="${MAX_WAIT:-86400}"
CLAIM="${CLAIM:-$DUMP_DIR/eval/claims}"
SEEN="$CLAIM/.seen"
mkdir -p "$CLAIM"
touch "$SEEN"

echo "WATCH start dump=$DUMP_DIR tasks=$TASKS ngpus=$NGPUS window=$WINDOW poll=${POLL}s"
deadline=$(( $(date +%s) + MAX_WAIT ))
launched=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  for ckpt in "$DUMP_DIR"/checkpoints/checkpoint_*; do
    [ -d "$ckpt" ] || continue
    step="$(basename "$ckpt" | sed 's/checkpoint_//')"
    grep -qx "$step" "$SEEN" && continue
    # authoritative completion marker (written last, by rank 0)
    [ -f "$ckpt/config.json" ] || { echo "WATCH skip $step: no config.json yet"; continue; }
    [ -d "$ckpt/sharded_model.tp00" ] || { echo "WATCH skip $step: no model shard"; continue; }
    # training_state is written before config.json but after the model save
    if [ ! -d "$ckpt/training_state" ]; then
      echo "WATCH skip $step: no training_state"; continue
    fi

    echo "WATCH claim step=$step $(date -Is)"
    claim="$CLAIM/step_$step"
    mkdir -p "$claim"
    # hardlink (not copy) so retention cannot pull the files out from under us
    for d in "$ckpt"/sharded_model.tp*; do
      [ -d "$d" ] && cp -al "$d" "$claim/$(basename "$d")" 2>/dev/null \
                  || cp -a "$d" "$claim/$(basename "$d")"
    done
    cp "$ckpt/config.json" "$claim/config.json"

    out="$DUMP_DIR/eval/native/${step}_win${WINDOW}_${TASKS//,/_}"
    mkdir -p "$out"
    if [ "${DRYRUN:-0}" = "1" ]; then
      echo "WATCH DRYRUN would submit step=$step ckpt=$claim -> $out"
      echo "$step" >> "$SEEN"
      launched=$((launched+1))
      continue
    fi
    echo "WATCH submit step=$step -> $out"
    CKPT="$claim" TASKS="$TASKS" NGPUS="$NGPUS" WINDOW="$WINDOW" GENLEN="$GENLEN" \
      BS="$BS" OUTROOT="$CLAIM/results" \
      sbatch --job-name=mova-eval-watch --partition=main --account=arch --qos=arch \
        --nodes=1 --ntasks-per-node="$NGPUS" --gpus-per-node="$NGPUS" \
        --cpus-per-task=8 --mem=0 \
        --signal=SIGTERM@60 --time=02:00:00 \
        --export=ALL,CKPT,TASKS,NGPUS,WINDOW,GENLEN,BS,OUTROOT \
        --output="$DUMP_DIR/eval/logs/step${step}_win${WINDOW}_%j.log" \
        "$REPO/tools/native_eval/evalsys_eval.sbatch" \
        || echo "WATCH submit FAILED step=$step"
    echo "$step" >> "$SEEN"
    launched=$((launched+1))
  done
  sleep "$POLL"
done
echo "WATCH done launched=$launched"