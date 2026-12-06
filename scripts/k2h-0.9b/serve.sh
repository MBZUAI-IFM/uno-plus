#!/usr/bin/env bash
# Serve K2-Horizon 0.9B with the pinned UNO engine (sglang).
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash scripts/k2h-0.9b/serve.sh [extra sglang args]
#
# Knobs: BLOCK (linear draft length, default 8), TREE_TOPK + TREE_NODES (tree
# draft instead of linear), PORT, MAX_RUNNING, CONTEXT_LENGTH, MEM_FRACTION.
# SERVE_PRINT_ONLY=1 prints the server command instead of taking a GPU.
#
# MODEL and ADAPTER are the two directories produced by "Export & conversion";
# the engine cannot read DCP checkpoints.
#
# Static YaRN rides in the exported config.json; no extra flag for it. It allows
# 131072 positions (8192 x 16), so the context defaults to that, not 147456.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

export TP=${TP:-1}
export CONTEXT_LENGTH=${CONTEXT_LENGTH:-131072}

exec bash "$ROOT/scripts/serve.sh" \
  --trust-remote-code \
  "$@"
