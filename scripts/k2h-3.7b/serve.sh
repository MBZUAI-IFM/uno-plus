#!/usr/bin/env bash
# Serve K2-Horizon 3.7B with the pinned UNO engine (sglang).
#
#   MODEL=<base model dir> ADAPTER=<Uno-Plus adapter dir> \
#     bash scripts/k2h-3.7b/serve.sh [extra sglang args]
#
# Knobs: BLOCK (linear draft length, default 8), TREE_TOPK + TREE_NODES (tree
# draft instead of linear), PORT, MAX_RUNNING, CONTEXT_LENGTH, MEM_FRACTION.
# SERVE_PRINT_ONLY=1 prints the server command instead of taking a GPU.
#
# MODEL and ADAPTER are local directories: the released HF base and Uno-Plus adapter
# (huggingface-cli download), or the two produced by "Export & conversion"; the engine
# cannot read DCP checkpoints.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export TP=${TP:-1}

# --uno-enable-rectifier loads the Uno-Plus causal head (rectifier_model.safetensors); the engine leaves it off by default.
exec bash "$ROOT/scripts/serve.sh" \
  --trust-remote-code --uno-enable-rectifier \
  "$@"
