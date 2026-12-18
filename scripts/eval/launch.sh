#!/usr/bin/env bash
# The one launcher of the served accuracy suite. Each scripts/<model>/eval.sh calls it.
#
#   launch.sh run   SETTING [uno|ar] [BLOCK=8] [NODES=1]   start (or resume) a run
#   launch.sh add   SETTING [uno|ar] [BLOCK=8] [NODES=1]   add server nodes to a running run
#   launch.sh grade RUN [--partial]                         re-grade a run on a CPU node
#
# EVAL_ENV is the setting's config (scripts/<model>/eval.env); SETTING names the run.
# The run name RUN is SETTING-b<BLOCK> for UNO linear, SETTING-tree-b<BLOCK>-k<TREE_TOPK>-q<TREE_NODES>
# for UNO tree (set TREE_TOPK and TREE_NODES), and SETTING for AR; the run lives in
# $UNO_EVAL_ROOT/runs/<RUN>/, and launching the same RUN again resumes it.
#
# `run` submits one CPU client job first, then NODES exclusive 8-GPU server jobs that start only once the
# client runs (--dependency=after), so no GPU node idles behind a queued client. The client pulls from every
# server that registers, stops them when all benchmarks are generated, and grades the run.
#
# Env: BENCHMARKS (default the 8 below) LIMIT MAX_TOKENS NGPU PER_SERVER WAIT_FOR_SERVERS (default 4 h)
#      CLIENT_SBATCH_ARGS / SERVER_SBATCH_ARGS  extra sbatch flags (account, partition, qos, time)
#      UNO_DRY_RUN=1  print the sbatch lines instead of submitting them
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
S=$UNO_REPO/scripts/eval
LOGS=$UNO_EVAL_ROOT/runs/logs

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

CMD=${1:?usage: launch.sh run|add SETTING [uno|ar] [BLOCK] [NODES]  |  launch.sh grade RUN [--partial]}; shift
read -r -a CLIENT_ARGS <<< "${CLIENT_SBATCH_ARGS:-}"
read -r -a SERVER_ARGS <<< "${SERVER_SBATCH_ARGS:-}"

if [[ $CMD == grade ]]; then
  RUN=${1:?usage: launch.sh grade RUN [--partial]}; shift
  RUN_DIR=$UNO_EVAL_ROOT/runs/$RUN
  [[ -f $RUN_DIR/run_manifest.json ]] || { echo "no run at $RUN_DIR" >&2; exit 2; }
  submit --parsable --job-name=sue-grade-$RUN --output=$LOGS/%x-%j.out "${CLIENT_ARGS[@]}" --export=ALL \
    $S/grade.sbatch "$RUN_DIR" "$@"
  exit 0
fi
[[ $CMD == run || $CMD == add ]] || { echo "unknown command: $CMD" >&2; exit 2; }

SETTING=${1:?SETTING}; MODE=${2:-uno} BLOCK=${3:-8} NODES=${4:-1}
: "${EVAL_ENV:?set EVAL_ENV to the setting config (scripts/<model>/eval.env)}"
EVAL_ENV=$(cd "$(dirname "$EVAL_ENV")" && pwd)/$(basename "$EVAL_ENV")
[[ -f $EVAL_ENV ]] || { echo "no config at $EVAL_ENV" >&2; exit 2; }
if [[ $MODE == ar ]]; then RUN=$SETTING
elif [[ -n ${TREE_TOPK:-} ]]; then export TREE_TOPK TREE_NODES=${TREE_NODES:?set TREE_NODES with TREE_TOPK}; RUN=$SETTING-tree-b$BLOCK-k$TREE_TOPK-q$TREE_NODES
elif [[ $MODE == uno ]]; then RUN=$SETTING-b$BLOCK
else echo "MODE must be uno or ar, got $MODE" >&2; exit 2; fi
export BENCHMARKS=${BENCHMARKS:-"aime26 gpqa_diamond gsm8k humaneval ifeval math500 mbpp mmlu_pro"}
export SETTING MODE BLOCK RUN EVAL_ENV WAIT_FOR_SERVERS=${WAIT_FOR_SERVERS:-14400}
# GPQA and LiveCodeBench are not redistributed here: build any missing benchmark file from its pinned public
# source before submitting (needs network; GPQA is gated on the Hugging Face Hub).
if [[ "${UNO_DRY_RUN:-0}" != "1" ]]; then
  # shellcheck disable=SC2086
  (cd "$UNO_REPO" && PYTHONPATH=$UNO_REPO python3 -m evaluation.data $BENCHMARKS) || {
    echo "benchmark data preparation failed. GPQA needs access to https://huggingface.co/datasets/Idavidrein/gpqa" >&2
    echo "(accept its terms, then 'huggingface-cli login'), or leave gpqa / gpqa_diamond out of BENCHMARKS." >&2
    exit 2; }
fi

RUN_DIR=$UNO_EVAL_ROOT/runs/$RUN
mkdir -p $RUN_DIR/servers $LOGS
res=(--exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64)
if [[ $CMD == run ]]; then
  rm -f $RUN_DIR/STOP $RUN_DIR/servers/*.url
  cli=$(submit --parsable --job-name=sue-cli-$RUN --output=$LOGS/%x-%j.out --cpus-per-task=8 --mem=16G \
    "${CLIENT_ARGS[@]}" --export=ALL $S/client.sbatch)
  dep=(--dependency=after:$cli)
else
  dep=()
fi
srv=()
for n in $(seq 1 $NODES); do
  srv+=($(submit --parsable --job-name=sue-srv-$RUN --output=$LOGS/%x-%j.out "${res[@]}" "${SERVER_ARGS[@]}" "${dep[@]}" \
    --export=ALL $S/serve_node.sbatch))
done
echo "servers ${srv[*]}"
[[ $CMD == run ]] && echo "run $RUN  client $cli  ->  $RUN_DIR"
[[ $CMD == run ]] && echo "score it when the run finishes:  python3 $UNO_REPO/evaluation/scoring/scores.py $RUN"
exit 0
