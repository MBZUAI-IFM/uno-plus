#!/usr/bin/env bash
# Serve K2-Horizon-375B-A23B with the pinned UNO engine (engine/sglang).
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash examples/k2h-375b/serve.sh [extra sglang args]
#
# Knobs: BLOCK (linear draft length, default 8), TREE_TOPK + TREE_NODES (tree
# draft instead of linear), PORT, MAX_RUNNING, CONTEXT_LENGTH, MEM_FRACTION.
# SERVE_PRINT_ONLY=1 prints the server command instead of taking a GPU.
#
# MODEL and ADAPTER are the two directories produced by "Export & conversion";
# the engine cannot read DCP checkpoints.
#
# TP8, one server per 8-GPU node. The adapter is two files: q/k/v/o in
# adapter_model.safetensors and the FFN-expert LoRA in mova/lora.safetensors.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export TP=${TP:-8}

exec bash "$ROOT/inference/serve.sh" \
  --trust-remote-code --uno-mova-lora --moe-runner-backend triton \
  "$@"
