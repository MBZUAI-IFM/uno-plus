#!/usr/bin/env bash
# Serve a UNO adapter with the pinned SGLang engine (engine/sglang).
#
#   MODEL=<hf model dir> ADAPTER=<hf adapter dir> bash inference/serve.sh [extra sglang args]
#
# Linear draft of BLOCK tokens by default. Set TREE_TOPK and TREE_NODES for the
# tree draft. MODEL and ADAPTER are the two directories produced by
# "Export & conversion"; the engine cannot read DCP checkpoints.
#
# Positional arguments are appended to the server command verbatim. That is how
# the per-model launchers in examples/<model>/serve.sh add the flags their base
# needs (--uno-mova-lora for the MoE bases, and so on); prefer those over
# calling this script bare.
set -euo pipefail

: "${MODEL:?set MODEL to an exported HF model directory}"
: "${ADAPTER:?set ADAPTER to an exported HF adapter directory}"
BLOCK=${BLOCK:-8}
TP=${TP:-1}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
MAX_RUNNING=${MAX_RUNNING:-16}

ENGINE=${ENGINE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/engine/sglang}
[ -d "$ENGINE/python/sglang" ] || {
  echo "engine missing: expected the sglang tree at $ENGINE" >&2
  exit 1
}
export PYTHONPATH="$ENGINE/python${PYTHONPATH:+:$PYTHONPATH}"

# Keep every cache off $HOME; a full home kills the server mid-run.
CACHE=${CACHE:-${TMPDIR:-/tmp}/uno-cache}
mkdir -p "$CACHE"/{hf,xdg,sglang/jit,flashinfer,triton}
export HF_HOME=$CACHE/hf XDG_CACHE_HOME=$CACHE/xdg
export SGLANG_CACHE_DIR=$CACHE/sglang SGLANG_JIT_CACHE_DIR=$CACHE/sglang/jit
export FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer TRITON_CACHE_DIR=$CACHE/triton

# MoE bases: without these two the routed-expert LoRA takes the slow path.
export SGLANG_UNO_MOVA_LORA_FAST=${SGLANG_UNO_MOVA_LORA_FAST:-all}

# sglang's own default is 600 s. With a cold JIT cache the kernels compile for
# longer than that and the server dies after the weights are already loaded.
export SGLANG_WARMUP_TIMEOUT=${SGLANG_WARMUP_TIMEOUT:-1800}

# The scheduler watchdog defaults to 300 s, which the first sampled request
# overruns while flashinfer's sampling kernels are still being traced on a cold
# JIT cache; the scheduler then takes a SIGQUIT and the server dies mid-run.
# The evaluation suite serves with 3600 for the same reason.
ARGS=(--model-path "$MODEL" --dtype bfloat16 --tp-size "$TP"
      --context-length "${CONTEXT_LENGTH:-147456}"
      --mem-fraction-static "${MEM_FRACTION:-0.85}"
      --attention-backend fa3 --disable-radix-cache
      --max-running-requests "$MAX_RUNNING"
      --watchdog-timeout "${WATCHDOG_TIMEOUT:-3600}"
      --speculative-algorithm UNO --uno-lora-path "$ADAPTER" --uno-fused-lora)

if [ -n "${TREE_TOPK:-}" ]; then
  # (depth, top-k, verified nodes per cycle) = (BLOCK-1, TREE_TOPK, TREE_NODES)
  ARGS+=(--speculative-num-steps $((BLOCK - 1))
         --speculative-eagle-topk "$TREE_TOPK"
         --speculative-num-draft-tokens "${TREE_NODES:?set TREE_NODES with TREE_TOPK}")
else
  ARGS+=(--speculative-num-steps 1 --speculative-eagle-topk 1
         --speculative-num-draft-tokens "$BLOCK")
fi

# Per-model flags from examples/<model>/serve.sh, and anything the caller adds.
ARGS+=("$@")

# SERVE_PRINT_ONLY=1 prints the command instead of running it, so the argv can be
# checked without taking a GPU.
if [[ "${SERVE_PRINT_ONLY:-0}" == "1" ]]; then
  printf 'python -m sglang.launch_server'
  printf ' %q' "${ARGS[@]}" --port "$PORT" --served-model-name served
  printf '\n'
  exit 0
fi

echo "serving on port $PORT: $(basename "$MODEL") + $(basename "$ADAPTER")"
exec python -m sglang.launch_server "${ARGS[@]}" --port "$PORT" --served-model-name served
