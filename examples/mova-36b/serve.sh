#!/usr/bin/env bash
# Serve K2-Horizon-MoVA-36B-A4B with the pinned UNO engine (engine/sglang).
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash examples/mova-36b/serve.sh [extra sglang args]
#
# Knobs: BLOCK (linear draft length, default 8), TREE_TOPK + TREE_NODES (tree
# draft instead of linear), PORT, MAX_RUNNING, CONTEXT_LENGTH, MEM_FRACTION.
# SERVE_PRINT_ONLY=1 prints the server command instead of taking a GPU.
#
# MODEL and ADAPTER are the two directories produced by "Export & conversion";
# the engine cannot read DCP checkpoints.
#
# The value experts and the routed FFN experts both carry LoRA, so the MoVA
# LoRA path must be on or the adapter is ignored.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export TP=${TP:-1}

exec bash "$ROOT/inference/serve.sh" \
  --uno-mova-lora --moe-runner-backend triton \
  --json-model-override-args '{"xllm_source_router_gemm_partitions":2}' \
  "$@"
