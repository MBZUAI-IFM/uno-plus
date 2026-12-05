#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --time=1-00:00:00
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
# Resources are given on the command line (full run: --exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64;
# smoke: --gres=gpu:2 --cpus-per-task=16 --mem=400G with NGPU=2).
# One exclusive node: 8 SGLang servers (one per GPU) behind one pull-style client, all benchmarks pooled.
# Env: SETTING=recycle|shared  MODE=uno|ar  TAG=<run name>  [BENCHMARKS] [LIMIT] [MAX_TOKENS] [NGPU=8] [PER_SERVER=16] [BLOCK=8]
# Re-submitting with the same TAG resumes: finished generations are skipped.
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
set -uo pipefail
: "${SETTING:?}" "${MODE:?}" "${TAG:?}"
REPO=$UNO_REPO
K=${K:-$UNO_EVAL_ROOT}
SG=${SGLANG_REPO:-$REPO/../../engine/sglang}
SG_PY=python
source $REPO/configs/$SETTING.env
NGPU=${NGPU:-8}; PER_SERVER=${PER_SERVER:-16}; BLOCK=${BLOCK:-8}
RUNS=$UNO_EVAL_ROOT/runs; RUN_DIR=$RUNS/$TAG; LOGS=$RUN_DIR/logs-$SLURM_JOB_ID; mkdir -p $LOGS
LOCAL=/tmp/${USER}_sue_$SLURM_JOB_ID; mkdir -p $LOCAL
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$UNO_EVAL_ROOT/cache/flashinfer}; mkdir -p $FLASHINFER_WORKSPACE_BASE
export SGLANG_WARMUP_TIMEOUT=${SGLANG_WARMUP_TIMEOUT:-1800}   # a cold JIT cache does not warm up inside the 600 s default
# Keep sglang's JIT cache and transformers' dynamic modules out of every user's home, and shared so they stay warm.
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$UNO_EVAL_ROOT/cache/xdg}
export HF_HOME=${HF_HOME:-$UNO_EVAL_ROOT/cache/hf}
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-$UNO_EVAL_ROOT/cache/sglang}
# sgl_kernel's build cache has its own variable and does not follow SGLANG_CACHE_DIR.
export SGLANG_JIT_CACHE_DIR=${SGLANG_JIT_CACHE_DIR:-$UNO_EVAL_ROOT/cache/sglang/jit}
mkdir -p $XDG_CACHE_HOME $HF_HOME $SGLANG_CACHE_DIR $SGLANG_JIT_CACHE_DIR
echo "job=$SLURM_JOB_ID host=$(hostname) setting=$SETTING mode=$MODE tag=$TAG gpus=$NGPU per_server=$PER_SERVER"
echo "sglang=$(git -C $SG log -1 --format=%h) dirty=$(git -C $SG status --short | wc -l) eval=$(git -C $REPO log -1 --format=%h)"

SERVER_ARGS=(--model-path $MODEL --host 127.0.0.1 --dtype bfloat16 --tp-size 1 --context-length 147456
  --mem-fraction-static 0.85 --attention-backend fa3 --disable-radix-cache --max-running-requests $PER_SERVER
  --watchdog-timeout 3600 --decode-log-interval 200 --log-level warning "${MODEL_SERVER_ARGS[@]}")
if [[ $MODE == uno ]]; then
  SERVER_ARGS+=(--speculative-algorithm UNO --uno-lora-path $ADAPTER --speculative-num-steps 1
    --speculative-eagle-topk 1 --speculative-num-draft-tokens $BLOCK "${UNO_SERVER_ARGS[@]}")
  RESERVE=$BLOCK; METHOD=speculative
else
  RESERVE=0; METHOD=ar
fi
BASE_PORT=$((20000 + (SLURM_JOB_ID % 200) * 100))
pids=(); urls=()
for i in $(seq 0 $((NGPU - 1))); do
  port=$((BASE_PORT + i)); urls+=("http://127.0.0.1:$port")
  CUDA_VISIBLE_DEVICES=$i TMPDIR=$LOCAL/tmp$i TRITON_CACHE_DIR=$LOCAL/triton$i PYTHONPATH=$SG/python \
    $SG_PY -m sglang.launch_server "${SERVER_ARGS[@]}" --port $port --served-model-name served > $LOGS/server$i.log 2>&1 &
  pids+=($!)
done
trap 'kill ${pids[@]} 2>/dev/null' EXIT
echo "waiting for ${#urls[@]} servers"
for url in "${urls[@]}"; do
  for t in $(seq 1 360); do
    curl -sf $url/health_generate >/dev/null 2>&1 && break
    sleep 5
  done
  curl -sf $url/health_generate >/dev/null 2>&1 || { echo "server $url did not become healthy"; tail -5 $LOGS/server*.log; exit 1; }
done
echo "all servers healthy $(date -u +%FT%TZ)"

export PATH=$(dirname $(command -v python3)):$PATH   # copy of the conda env sglang-uno; no conda activate needed
export PYTHONPATH=$REPO NLTK_DATA=$UNO_EVAL_ROOT/nltk_data
export NANO_SGLANG_BASE_URL=$(IFS=,; echo "${urls[*]}") NANO_SGLANG_MODEL=served NANO_SGLANG_TOKENIZER_PATH=$MODEL
export NANO_SGLANG_RESULTS_ROOT=$RUNS NANO_SGLANG_RUN_NAME=$TAG NANO_SGLANG_DATA_ROOT=$UNO_REPO/evaluation/data
export NANO_SGLANG_BENCHMARKS="${BENCHMARKS:-gsm8k math500 aime24 aime25 aime26 humaneval mbpp lcbv6 gpqa gpqa_diamond mmlu mmlu_pro arc_c ifeval}"
export NANO_SGLANG_LIMIT="${LIMIT:-}" NANO_SGLANG_NUM_SAMPLES=1 NANO_SGLANG_MAX_CONCURRENCY=$PER_SERVER
export NANO_SGLANG_CONTEXT_LENGTH=147456 NANO_SGLANG_MAX_TOKENS="${MAX_TOKENS:-131072}" NANO_SGLANG_RESERVE_TOKENS=$RESERVE
export NANO_SGLANG_TEMPERATURE=1.0 NANO_SGLANG_TOP_K=0 NANO_SGLANG_TOP_P=0.95 NANO_SGLANG_IGNORE_EOS=0
export NANO_SGLANG_STOP_TOKEN_IDS=1,250019 NANO_SGLANG_REQUEST_TIMEOUT=43200 NANO_SGLANG_MAX_RETRIES=3
export NANO_SGLANG_METHOD=$METHOD NANO_SGLANG_STATS_SOURCE=official NANO_SGLANG_REQUIRE_DECODE_STATS=1
export NANO_SGLANG_SERVER_GPU_COUNT=$NGPU NANO_SGLANG_REVISION=$(git -C $SG log -1 --format=%h)
cd $REPO
python -m evaluation.client > $LOGS/generation.out 2> $LOGS/generation.err; echo "generation rc=$? $(date -u +%FT%TZ)"
kill ${pids[@]} 2>/dev/null; wait 2>/dev/null   # free the GPUs before grading
bash $REPO/evaluation/grade.sh $RUN_DIR $LOGS
echo "done $(date -u +%FT%TZ)"
