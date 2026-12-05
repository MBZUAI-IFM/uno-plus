#!/usr/bin/env bash
# usage: launch.sh SETTING MODE TAG NODES      (env: BENCHMARKS LIMIT MAX_TOKENS NGPU PER_SERVER BLOCK ...)
# Submits NODES server jobs (one exclusive 8-GPU node each) and the client job. Same TAG = resume.
# Add servers to a running run:  launch.sh --add SETTING MODE TAG NODES
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
ADD=0; [[ ${1:-} == --add ]] && { ADD=1; shift; }
SETTING=$1 MODE=$2 TAG=$3 NODES=$4
S=$UNO_REPO/evaluation/slurm; RUN_DIR=$UNO_EVAL_ROOT/runs/$TAG
# UNO_DRY_RUN=1 prints the submissions instead of making them, so a launch can be
# checked without putting GPU nodes in the queue.
submit() {
  if [[ "${UNO_DRY_RUN:-0}" == "1" ]]; then
    # The line goes to stderr and a fake id to stdout, because the callers read
    # stdout as the --parsable job id.
    { printf 'would submit: sbatch'; printf ' %q' "$@"; printf '\n'; } >&2
    echo 0
  else
    sbatch "$@"
  fi
}
LOGS=$UNO_EVAL_ROOT/runs/logs
mkdir -p $RUN_DIR/servers $UNO_EVAL_ROOT/runs/logs
if [[ $ADD == 0 ]]; then rm -f $RUN_DIR/STOP $RUN_DIR/servers/*.url; fi
export SETTING MODE TAG
res=(--exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64)
for n in $(seq 1 $NODES); do
  submit --parsable --job-name=sue-srv-$TAG --output=$LOGS/%x-%j.out "${res[@]}" --export=ALL $S/serve_node.sbatch
done
if [[ $ADD == 0 ]]; then submit --parsable --job-name=sue-cli-$TAG --output=$LOGS/%x-%j.out --export=ALL $S/client.sbatch; fi
