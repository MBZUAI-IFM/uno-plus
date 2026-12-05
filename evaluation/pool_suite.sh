#!/usr/bin/env bash
# usage: pool_suite.sh SETTING MODE BLOCK [NODES=1]      (env: TREE_TOPK TREE_NODES for UNO tree mode)
# One pull-suite run with all 8 benchmarks in a single queue (TAG pool-SETTING-bBLOCK, or pool-SETTING for AR;
# tree mode: pool-SETTING-tree-bBLOCK-kTREE_TOPK-qTREE_NODES).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
SETTING=$1 MODE=$2 BLOCK=$3 NODES=${4:-1}
export BLOCK
if [[ $MODE == ar ]]; then TAG=pool-$SETTING
elif [[ -n ${TREE_TOPK:-} ]]; then export TREE_TOPK TREE_NODES=${TREE_NODES:?}; TAG=pool-$SETTING-tree-b$BLOCK-k$TREE_TOPK-q$TREE_NODES
else TAG=pool-$SETTING-b$BLOCK; fi
export BENCHMARKS="aime26 gpqa_diamond gsm8k humaneval ifeval math500 mbpp mmlu_pro"
exec bash $(dirname $0)/${LAUNCHER:-launch_dep.sh} $SETTING $MODE $TAG $NODES
