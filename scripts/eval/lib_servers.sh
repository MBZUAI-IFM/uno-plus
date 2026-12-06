# Shared by serve_node.sbatch: build the sglang server command for a setting/mode and start NGPU servers.
# Needs: SETTING MODE RUN EVAL_ENV. Defines RUN_DIR LOGS REG and the functions below.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
K=${K:-$UNO_EVAL_ROOT}
REPO=$UNO_REPO
SG=${SGLANG_REPO:-$REPO/sglang}
SG_PY=python
source $EVAL_ENV
NGPU=${NGPU:-8}; PER_SERVER=${PER_SERVER:-16}; BLOCK=${BLOCK:-8}
TP=${TP:-1}; NSERV=$((NGPU / TP))   # one server per TP GPUs (TP=8: a single server per node)
RUNS=$UNO_EVAL_ROOT/runs; RUN_DIR=$RUNS/$RUN; REG=$RUN_DIR/servers
LOGS=$RUN_DIR/logs-${SLURM_JOB_ID:-local}; mkdir -p $LOGS $REG
LOCAL=/tmp/${USER}_sue_${SLURM_JOB_ID:-local}; mkdir -p $LOCAL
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
[[ -n ${SERVER_ENV:-} ]] && eval "export $SERVER_ENV"   # per-setting env that needs $LOCAL (scripts/k2h-375b/eval.env)

build_server_args() {  # sets SERVER_ARGS, RESERVE, METHOD
  SERVER_ARGS=(--model-path $MODEL --dtype bfloat16 --tp-size $TP --context-length ${CONTEXT_LENGTH:-147456}
    --mem-fraction-static ${MEM_FRACTION:-0.85} --attention-backend fa3 --disable-radix-cache --max-running-requests $PER_SERVER
    --watchdog-timeout 3600 --decode-log-interval 200 --log-level warning "${MODEL_SERVER_ARGS[@]}")
  if [[ $MODE == uno && -n ${TREE_TOPK:-} ]]; then
    # ReplaySSM (--enable-linear-replayssm-spec) only supports a linear draft chain (eagle-topk 1); sglang rejects it
    # for tree verify (attention_hook.py). Drop it and its cache-len value here so one setting serves linear and tree.
    local ua=() skip=0 a
    for a in "${UNO_SERVER_ARGS[@]}"; do
      if (( skip )); then skip=0; continue; fi
      case $a in
        --enable-linear-replayssm-spec) echo "tree mode: drop $a"; continue ;;
        --linear-replayssm-cache-len) echo "tree mode: drop $a"; skip=1; continue ;;
      esac
      ua+=("$a")
    done
    # Tree (block, top-k, verify nodes) = (BLOCK, TREE_TOPK, TREE_NODES): depth BLOCK-1, at most TREE_NODES verified per cycle.
    SERVER_ARGS+=(--speculative-algorithm UNO --uno-lora-path $ADAPTER --speculative-num-steps $((BLOCK - 1))
      --speculative-eagle-topk $TREE_TOPK --speculative-num-draft-tokens ${TREE_NODES:?} "${ua[@]}")
    RESERVE=$((TREE_NODES > BLOCK ? TREE_NODES : BLOCK)); METHOD=speculative
  elif [[ $MODE == uno ]]; then
    SERVER_ARGS+=(--speculative-algorithm UNO --uno-lora-path $ADAPTER --speculative-num-steps 1
      --speculative-eagle-topk 1 --speculative-num-draft-tokens $BLOCK "${UNO_SERVER_ARGS[@]}")
    RESERVE=$BLOCK; METHOD=speculative
  else
    RESERVE=0; METHOD=ar
  fi
}

start_servers() {  # HOST ; fills pids[] ports[]
  local host=$1
  pids=(); ports=()
  local base=$((20000 + (SLURM_JOB_ID % 200) * 100))
  for i in $(seq 0 $((NSERV - 1))); do
    local port=$((base + i)); ports+=($port)
    CUDA_VISIBLE_DEVICES=$(seq -s, $((i * TP)) $((i * TP + TP - 1))) TMPDIR=$LOCAL/tmp$i TRITON_CACHE_DIR=$LOCAL/triton$i PYTHONPATH=$SG/python \
      $SG_PY -m sglang.launch_server "${SERVER_ARGS[@]}" --host $host --port $port --served-model-name served \
      > $LOGS/server$i.log 2>&1 &
    pids+=($!)
  done
}

wait_healthy() {  # URL [PID] ; up to 30 minutes, or fail at once if the server process PID has exited
  local url=$1 pid=${2:-}
  for t in $(seq 1 360); do
    [[ -n $pid ]] && ! kill -0 $pid 2>/dev/null && return 1
    curl -sf --max-time 30 $url/health_generate >/dev/null 2>&1 && return 0; sleep 5
  done
  return 1
}
