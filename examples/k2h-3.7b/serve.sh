#!/usr/bin/env bash
# Serve K2-Horizon 3.7B with the pinned UNO engine (engine/sglang).
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash examples/k2h-3.7b/serve.sh [extra sglang args]
#
# Knobs: BLOCK (linear draft length, default 8), TREE_TOPK + TREE_NODES (tree
# draft instead of linear), PORT, MAX_RUNNING, CONTEXT_LENGTH, MEM_FRACTION.
# SERVE_PRINT_ONLY=1 prints the server command instead of taking a GPU.
#
# MODEL and ADAPTER are the two directories produced by "Export & conversion";
# the engine cannot read DCP checkpoints.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export TP=${TP:-1}

exec bash "$ROOT/inference/serve.sh" \
  --trust-remote-code \
  "$@"
