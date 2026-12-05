#!/usr/bin/env bash
# usage: launch_dep.sh SETTING MODE TAG NODES      (env: BENCHMARKS LIMIT MAX_TOKENS NGPU PER_SERVER BLOCK ...)
# Like launch.sh, but the small CPU client (8 cores, main/arch) is submitted first and the server nodes only start
# once it runs (--dependency=after), so no GPU node sits idle behind a queued client. The client waits up to
# WAIT_FOR_SERVERS seconds (default here 4 h) for the first server to register.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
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
rm -f $RUN_DIR/STOP $RUN_DIR/servers/*.url
export SETTING MODE TAG WAIT_FOR_SERVERS=${WAIT_FOR_SERVERS:-14400}
cli=$(submit --parsable --job-name=sue-cli-$TAG --output=$LOGS/%x-%j.out --partition=main --account=arch --qos=arch --cpus-per-task=8 --mem=16G --export=ALL $S/client.sbatch)
res=(--exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64)
for n in $(seq 1 $NODES); do
  submit --parsable --job-name=sue-srv-$TAG --output=$LOGS/%x-%j.out "${res[@]}" --dependency=after:$cli --export=ALL $S/serve_node.sbatch
done
echo "client $cli"
