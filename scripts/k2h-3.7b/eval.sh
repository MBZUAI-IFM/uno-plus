#!/usr/bin/env bash
# The 12-benchmark suite (accuracy and acceptance length) for K2-Horizon 3.7B, through the served engine.
# Same benchmarks and data as the acceptance-length rows of the Uno-Plus model cards.
#
#   MODEL=<exported base> ADAPTER=<exported adapter> \
#     bash scripts/k2h-3.7b/eval.sh [uno|ar] [BLOCK=8] [NODES=1]       start (or resume) a run
#   bash scripts/k2h-3.7b/eval.sh add [uno|ar] [BLOCK=8] [NODES=1]     add server nodes to a running run
#   bash scripts/k2h-3.7b/eval.sh grade RUN [--partial]                re-grade a run on a CPU node
#
# Defaults: uno, block 8, one 8-GPU server node. `ar` is the AR baseline on the same
# questions. For the tree draft set TREE_TOPK and TREE_NODES. The run is named
# k2h37b-b<BLOCK> (k2h37b for AR) and is graded automatically when generation finishes;
# read it with  python3 evaluation/scoring/scores.py k2h37b-b8
#
# Server flags come from eval.env next to this script, which reads MODEL and ADAPTER
# from the environment. Set UNO_EVAL_ROOT to shared storage before a real run: runs,
# logs and caches are written there, and it must never be $HOME. Cluster routing goes
# in CLIENT_SBATCH_ARGS / SERVER_SBATCH_ARGS (e.g. "--account=... --partition=...").
# UNO_DRY_RUN=1 prints the sbatch lines instead of submitting them.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LAUNCH=$HERE/../eval/launch.sh
export EVAL_ENV=$HERE/eval.env
export BENCHMARKS=${BENCHMARKS:-"aime24 aime25 aime26 gpqa gpqa_diamond gsm8k humaneval ifeval lcbv6 math500 mbpp mmlu_pro"}

case ${1:-} in
  grade) shift; exec bash "$LAUNCH" grade "$@" ;;
  add)   shift; CMD=add ;;
  *)     CMD=run ;;
esac
: "${MODEL:?set MODEL to an exported HF base directory}"
: "${ADAPTER:?set ADAPTER to an exported HF adapter directory}"
export MODEL ADAPTER
exec bash "$LAUNCH" $CMD k2h37b "$@"
