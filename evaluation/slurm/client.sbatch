#!/usr/bin/env bash
#SBATCH --account=arch
#SBATCH --partition=main
#SBATCH --qos=arch
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
# No #SBATCH --output here on purpose: a relative path resolves against the submit
# directory, and slurm fails the job outright when that directory has no runs/logs.
# launch.sh passes an absolute --output; a direct sbatch gets slurm-%j.out in cwd.
# The pull-style client of a run: discovers the servers registered by serve_node.sbatch jobs, pools all
# benchmarks, then stops the servers and grades. Re-submitting with the same TAG resumes the run.
# Env: SETTING MODE TAG  [BENCHMARKS LIMIT MAX_TOKENS PER_SERVER=16 BLOCK=8 WAIT_FOR_SERVERS=1800]
: "${UNO_REPO:?export UNO_REPO (see evaluation/env.sh) before sbatch}"
set -uo pipefail
: "${SETTING:?}" "${MODE:?}" "${TAG:?}"
REPO=$UNO_REPO
source $REPO/configs/$SETTING.env
PER_SERVER=${PER_SERVER:-16}; BLOCK=${BLOCK:-8}
RUNS=$UNO_EVAL_ROOT/runs; RUN_DIR=$RUNS/$TAG; REG=$RUN_DIR/servers; LOGS=$RUN_DIR/logs-client-$SLURM_JOB_ID
mkdir -p $LOGS $REG
if [[ $MODE == uno ]]; then RESERVE=$BLOCK; METHOD=speculative; else RESERVE=0; METHOD=ar; fi
# Tree mode (TREE_TOPK/TREE_NODES, see lib_servers.sh) writes up to TREE_NODES KV slots per verify.
if [[ $MODE == uno && -n ${TREE_TOPK:-} ]]; then RESERVE=$((TREE_NODES > BLOCK ? TREE_NODES : BLOCK)); fi
export PATH=$(dirname $(command -v python3)):$PATH   # copy of the conda env sglang-uno; no conda activate needed
export PYTHONPATH=$REPO PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NLTK_DATA=$UNO_EVAL_ROOT/nltk_data
# Keep transformers' dynamic modules out of every user's home (trust_remote_code models write there).
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$UNO_EVAL_ROOT/cache/xdg}
export HF_HOME=${HF_HOME:-$UNO_EVAL_ROOT/cache/hf}
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-$UNO_EVAL_ROOT/cache/sglang}
export SGLANG_JIT_CACHE_DIR=${SGLANG_JIT_CACHE_DIR:-$UNO_EVAL_ROOT/cache/sglang/jit}
mkdir -p $XDG_CACHE_HOME $HF_HOME $SGLANG_CACHE_DIR $SGLANG_JIT_CACHE_DIR
export NANO_SGLANG_SERVER_REGISTRY=$REG NANO_SGLANG_WAIT_FOR_SERVERS=${WAIT_FOR_SERVERS:-1800}
export NANO_SGLANG_MODEL=served NANO_SGLANG_TOKENIZER_PATH=$MODEL
export NANO_SGLANG_RESULTS_ROOT=$RUNS NANO_SGLANG_RUN_NAME=$TAG NANO_SGLANG_DATA_ROOT=${DATA_ROOT_OVERRIDE:-$UNO_REPO/evaluation/data}
export NANO_SGLANG_BENCHMARKS="${BENCHMARKS:-gsm8k math500 aime24 aime25 aime26 humaneval mbpp lcbv6 gpqa gpqa_diamond mmlu mmlu_pro arc_c ifeval}"
export NANO_SGLANG_LIMIT="${LIMIT:-}" NANO_SGLANG_NUM_SAMPLES=${NUM_SAMPLES_OVERRIDE:-1} NANO_SGLANG_MAX_CONCURRENCY=$PER_SERVER
export NANO_SGLANG_CONTEXT_LENGTH=147456 NANO_SGLANG_MAX_TOKENS="${MAX_TOKENS:-131072}" NANO_SGLANG_RESERVE_TOKENS=$RESERVE
# Sampling. The defaults are the suite's own protocol; a setting (configs/*.env) can override them to
# match another protocol, e.g. z-lab's dflash benchmark uses top-k 20 instead of 0.
export NANO_SGLANG_TEMPERATURE=${CLIENT_TEMPERATURE:-1.0} NANO_SGLANG_TOP_K=${CLIENT_TOP_K:-0}
export NANO_SGLANG_TOP_P=${CLIENT_TOP_P:-0.95} NANO_SGLANG_IGNORE_EOS=0
export NANO_SGLANG_STOP_TOKEN_IDS=${CLIENT_STOP_TOKEN_IDS:-1,250019} NANO_SGLANG_REQUEST_TIMEOUT=43200 NANO_SGLANG_MAX_RETRIES=3
# Settings for other model families override the K2H stop ids / chat-template kwargs (configs/*.env).
[[ -n ${CLIENT_CHAT_TEMPLATE_KWARGS:-} ]] && export NANO_SGLANG_CHAT_TEMPLATE_KWARGS=$CLIENT_CHAT_TEMPLATE_KWARGS
export NANO_SGLANG_METHOD=$METHOD NANO_SGLANG_STATS_SOURCE=official NANO_SGLANG_REQUIRE_DECODE_STATS=1
export NANO_SGLANG_REVISION=${SGLANG_REVISION:-$(git -C ${SGLANG_REPO:-$REPO/../../engine/sglang} log -1 --format=%h)}
echo "client job=$SLURM_JOB_ID host=$(hostname) tag=$TAG registry=$REG"
cd $REPO
python -m evaluation.client > $LOGS/generation.out 2> $LOGS/generation.err; rc=$?
echo "generation rc=$rc $(date -u +%FT%TZ)"
touch $RUN_DIR/STOP   # the server jobs shut down
[[ $rc == 0 ]] || { tail -5 $LOGS/generation.err; exit $rc; }
GRADER_NUM_PROCESSES=${GRADER_NUM_PROCESSES:-32} bash $REPO/evaluation/grade.sh $RUN_DIR $LOGS
echo "done $(date -u +%FT%TZ)"
