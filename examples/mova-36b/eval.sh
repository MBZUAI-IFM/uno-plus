#!/usr/bin/env bash
# One pull-suite run of all 8 benchmarks for K2-Horizon-MoVA-36B-A4B, through the served engine.
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash examples/mova-36b/eval.sh [uno|ar] [BLOCK] [NODES]
#
# Defaults: uno, block 8, one 8-GPU server node. The AR baseline for the same
# questions is `ar`. For the tree draft set TREE_TOPK and TREE_NODES.
#
# Server flags come from evaluation/configs/mova36b.env, which reads MODEL and
# ADAPTER from the environment. Set UNO_EVAL_ROOT to shared storage before a real
# run: runs, logs and caches are written there, and it must never be $HOME.
# UNO_DRY_RUN=1 prints the sbatch lines instead of submitting them.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

: "${MODEL:?set MODEL to an exported HF base directory}"
: "${ADAPTER:?set ADAPTER to an exported HF adapter directory}"
export MODEL ADAPTER

MODE=${1:-uno} BLOCK=${2:-8} NODES=${3:-1}

source "$ROOT/evaluation/env.sh"
bash "$ROOT/evaluation/pool_suite.sh" mova36b "$MODE" "$BLOCK" "$NODES"

if [[ $MODE == ar ]]; then RUN=mova36b
elif [[ -n ${TREE_TOPK:-} ]]; then RUN=mova36b-tree-b$BLOCK-k$TREE_TOPK-q${TREE_NODES:-}
else RUN=mova36b-b$BLOCK; fi
echo "score it when the run finishes:  python3 $ROOT/evaluation/scoring/scores.py $RUN"
