#!/usr/bin/env bash
# Native xLLM eval of ONE MoVA+LoRA checkpoint on ONE node.
#
# Why native rather than lm-eval/HF: xllm/generation.py already implements the
# block-diffusion (Jacobi) decode loop -- window_size speculative tokens per
# forward with `discard_kv_length` cache trimming and per-example NFE counting
# -- which is exactly the objective under test.  xllm/eval/runner.py records
# `nfes` and `generation_time` per task, so the decode metrics come for free.
#
# Env knobs (all optional):
#   CKPT      checkpoint dir                (required)
#   TASKS     comma list of task names      (default aime24)
#   NGPUS     GPUs on this node             (default 8)
#   WINDOW    Jacobi window == train block  (default 2, the staged block_size)
#   GENLEN    max generated tokens          (default 1024)
#   BS        prompts per batch             (default 8)
#   NCCL_TIMEOUT  seconds                   (default 10800)
#   OUTROOT   where results land            (default under the run dir)
#
# Two things that are easy to get wrong here:
#   * NCCL_TIMEOUT must exceed the wall time of the slowest data-parallel rank.
#     With 30 AIME problems and 4 dp ranks, three ranks get only padding batches
#     (xllm/eval/runner.py:245-248), finish instantly, and then block in
#     `avg_dist_dict`'s reduce_scalar while rank 0 generates.  The stock 600 s
#     watchdog kills the job *after* a correct 20-minute generation.
#   * BS smaller than the dataset divided by the dp world size makes every rank
#     do real work in parallel instead of one rank doing all of it.
set -euo pipefail
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$REPO/scripts/env.sh"

CKPT="${CKPT:?set CKPT to a checkpoint_ dir}"
TASKS="${TASKS:-aime24}"
NGPUS="${NGPUS:-8}"
WINDOW="${WINDOW:-2}"
GENLEN="${GENLEN:-1024}"
BS="${BS:-8}"
NCCL_TIMEOUT="${NCCL_TIMEOUT:-10800}"
# The per-sample dump path (xllm/eval/utils.py:453) rmtree"s the same directory
# from every mp rank at once and races itself; scores do not depend on it.
WRITE_EVAL="${WRITE_EVAL:-false}"
TASKS_ROOT="${TASKS_ROOT:-$REPO/tools/native_eval/tasks}"
EVALSYS_ENTRY="${EVALSYS_ENTRY:-$REPO/tools/native_eval/evalsys_eval_entry.py}"

STEP="$(basename "$CKPT" | sed 's/checkpoint_//')"
OUTROOT="${OUTROOT:-$(dirname "$(dirname "$CKPT")")/eval/native}"
DUMP="$OUTROOT/${STEP}_win${WINDOW}_${TASKS//,/_}"
mkdir -p "$DUMP"

echo "EVAL_JOB ckpt=$CKPT step=$STEP ngpus=$NGPUS window=$WINDOW genlen=$GENLEN bs=$BS"
echo "EVAL_JOB tasks=$TASKS dump=$DUMP"

# Pre-create the per-task sample-dump dirs.  With --valid.write_eval true,
# xllm/eval/utils.py:412 has only data-parallel rank 0 create them and the other
# ranks block in wait_for_folder_to_exists; on this NFS that occasionally times
# out at 300 s *after* the eval has already finished.  Creating them up front
# turns the wait into a no-op.
IFS=',' read -ra _tasks <<< "$TASKS"
for _t in "${_tasks[@]}"; do
  case "$_t" in
    *_k=*|mmlu*|arabic_mmlu*) continue ;;  # suffixed names carry k=/rfs= params
  esac
  mkdir -p "$DUMP/eval_results/${_t}-test"
done
echo "EVAL_JOB gen_cfg: $(python -c "import json;print(json.dumps(json.load(open('$CKPT/config.json'))['model'],sort_keys=True)[:400])")"

# window_size must not exceed the chunk the model was trained at, and the
# checkpoint's TP size must be honoured: reload_model raises NotImplementedError
# if the requested MP differs from the checkpoint's.
MP="$(python -c "import json;print(json.load(open('$CKPT/config.json'))['model_parallel_size'])")"
echo "EVAL_JOB checkpoint_model_parallel_size=$MP"

srun -u --nodes=1 --ntasks="$NGPUS" --ntasks-per-node="$NGPUS" \
     --gpus-per-node="$NGPUS" --cpus-per-task=8 --cpu-bind=cores --gpu-bind=none \
     --kill-on-bad-exit=0 \
     "$PY" "$EVALSYS_ENTRY" \
  --checkpoint_dir "$CKPT" \
  --full_state false \
  --model_parallel_size "$MP" \
  --nccl_timeout "$NCCL_TIMEOUT" \
  --dump_dir "$DUMP" \
  --dtype bf16 \
  --verbose true \
  --valid.tasks_str "$TASKS" \
  --valid.tasks_root_dir "$TASKS_ROOT" \
  --valid.batch_size "$BS" \
  --valid.gen_seq_len "$GENLEN" \
  --valid.window_size "$WINDOW" \
  --valid.use_sampling false \
  --valid.write_eval "${WRITE_EVAL:-false}"

echo "EVAL_JOB_DONE step=$STEP rc=$?"
[ -f "$DUMP/results.json" ] && cat "$DUMP/results.json"
echo "EVAL_JOB_ALL_DONE"