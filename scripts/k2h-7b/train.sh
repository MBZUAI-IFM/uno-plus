#!/usr/bin/env bash
# K2-Horizon 7B Uno-Plus training: fixed block size 8, position-weighted TV loss (w_j = exp(-j/7)),
# vanilla causal head + confidence head, LoRA on 18 of 36 layers (skip ids below). 8 nodes x 8 GPUs, GBS 128.
#
# This file intentionally leaves site-specific Slurm routing unset. Add
# --partition/--account/--qos at sbatch time if your cluster requires them.
#
# LoRA:
#   sbatch --export=ALL,ADAPTER_INIT=lora,SAVE_ROOT=/path/to/runs \
#     scripts/k2h-7b/train.sh
#
# PiSSA:
#   sbatch --export=ALL,ADAPTER_INIT=pissa,SAVE_ROOT=/path/to/runs \
#     scripts/k2h-7b/train.sh

#SBATCH --job-name=k2h7b-uno-plus
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --constraint=nvidia_h200
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

# Locate the repository checkout. Under sbatch, BASH_SOURCE is Slurm's spool copy
# of this script (/var/spool/slurmd/jobN/slurm_script), so fall back to the
# submit directory (or its parent, for submissions from scripts/). An explicit
# REPO_ROOT wins over both and must be a valid checkout. (MOVA_SRC is not used:
# an older env.sh exports it for a different checkout.)
resolve_repo_root() {
  local marker="xllm/training" candidate
  if [[ -n "${REPO_ROOT:-}" ]]; then
    candidate="${REPO_ROOT}"
    if [[ ! -d "${candidate}/${marker}" ]]; then
      echo "REPO_ROOT=${candidate} does not contain ${marker}" >&2
      return 1
    fi
    (cd "${candidate}" && pwd)
    return
  fi
  for candidate in "$(dirname "${BASH_SOURCE[0]}")/../.." \
      ${SLURM_SUBMIT_DIR:+"${SLURM_SUBMIT_DIR}" "${SLURM_SUBMIT_DIR}/.."}; do
    if [[ -d "${candidate}/${marker}" ]]; then
      (cd "${candidate}" && pwd)
      return
    fi
  done
  echo "Cannot locate the repository checkout (no ${marker} next to this script" \
    "or under SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset}); set REPO_ROOT" >&2
  return 1
}
REPO_ROOT="$(resolve_repo_root)"

MODE="${MODE:-train}"                 # train or bench
ADAPTER_INIT="${ADAPTER_INIT:-lora}"   # lora or pissa
RECTIFIER_TYPE="${RECTIFIER_TYPE:-vanilla}"
LORA_RANK="${LORA_RANK:-128}"
# LoRA on 18 of 36 layers: these 18 layers keep the frozen base weights (the released adapters use the same ids).
LORA_SKIP_LAYER_IDS="${LORA_SKIP_LAYER_IDS:-1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,32,33}"
LORA_ALPHA="${LORA_ALPHA:-$((LORA_RANK * 16))}"
CONFIDENCE_ALPHA="${CONFIDENCE_ALPHA:-1.0}"
JOB_ID="${SLURM_JOB_ID:-local}"
DRY_RUN="${BBQ_DRY_RUN:-0}"

BBQ_OT_ROOT="${BBQ_OT_ROOT:-}"
DATA_ROOT="${DATA_ROOT:-${BBQ_OT_ROOT:+$BBQ_OT_ROOT/arrow_4k}}"
DATA_DIR="${DATA_DIR:-${DATA_ROOT:+$DATA_ROOT/data/shards}}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
PYTHON="${PYTHON:-python}"

# The checked-in trainer currently supports standard LoRA. Until PiSSA is
# merged into this trainer, point PiSSA runs at a validated PiSSA-capable checkout with
# PISSA_SOURCE_ROOT.
PISSA_SOURCE_ROOT="${PISSA_SOURCE_ROOT:-}"

case "$ADAPTER_INIT" in
  lora)
    SOURCE_ROOT="${SOURCE_ROOT:-$REPO_ROOT}"
    LORA_INIT_ARGS=()
    ;;
  pissa)
    : "${PISSA_SOURCE_ROOT:?Set PISSA_SOURCE_ROOT for ADAPTER_INIT=pissa}"
    SOURCE_ROOT="${SOURCE_ROOT:-$PISSA_SOURCE_ROOT}"
    LORA_INIT_ARGS=(--model.lora_init pissa)
    ;;
  *)
    echo "ADAPTER_INIT must be lora or pissa; got $ADAPTER_INIT" >&2
    exit 2
    ;;
esac

TRAINER="${TRAINER:-$SOURCE_ROOT/train_dense.py}"

case "$MODE" in
  bench)
    STEPS="${STEPS:-60}"
    CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-}"
    LOG_WANDB="${LOG_WANDB:-false}"
    ;;
  train)
    STEPS="${STEPS:-9375}"
    CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-3125,6250,9375}"
    LOG_WANDB="${LOG_WANDB:-false}"
    ;;
  *)
    echo "MODE must be train or bench; got $MODE" >&2
    exit 2
    ;;
esac
WANDB_PROJECT="${WANDB_PROJECT:-Jacobi-Diffusion}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_NAME_PREFIX="${WANDB_NAME_PREFIX:-}"

RUN_NAME="${RUN_NAME:-k2h7b-uno-plus-${ADAPTER_INIT}-b8pos-${RECTIFIER_TYPE}-r${LORA_RANK}-conf${CONFIDENCE_ALPHA}-${JOB_ID}}"
SAVE_ROOT="${SAVE_ROOT:-${BBQ_OT_ROOT:+$BBQ_OT_ROOT/training_examples}}"
SAVE="${SAVE:-$SAVE_ROOT/$RUN_NAME}"

: "${DATA_ROOT:?Set DATA_ROOT, or set BBQ_OT_ROOT containing arrow_4k}"
: "${DATA_DIR:?Set DATA_DIR to the Arrow shard directory}"
: "${BASE_MODEL_DIR:?Set BASE_MODEL_DIR}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH}"
: "${SAVE_ROOT:?Set SAVE_ROOT, or set BBQ_OT_ROOT}"

if [[ "${SLURM_NNODES:-8}" != "8" ]]; then
  echo "This example is configured for 8 nodes; got SLURM_NNODES=${SLURM_NNODES:-unset}" >&2
  exit 2
fi
if [[ "${SLURM_NTASKS:-64}" != "64" ]]; then
  echo "This example is configured for 64 tasks; got SLURM_NTASKS=${SLURM_NTASKS:-unset}" >&2
  exit 2
fi
if [[ "$RECTIFIER_TYPE" != "vanilla" ]]; then
  echo "This example is pinned to vanilla rectifier; got RECTIFIER_TYPE=$RECTIFIER_TYPE" >&2
  exit 2
fi
if [[ "$LORA_RANK" != "128" ]]; then
  echo "This example is pinned to rank 128; got LORA_RANK=$LORA_RANK" >&2
  exit 2
fi
if [[ "$ADAPTER_INIT" == "pissa" ]] && ! grep -q "lora_init" "$SOURCE_ROOT/xllm/config.py"; then
  echo "PiSSA requires a trainer checkout with model.lora_init support: $SOURCE_ROOT" >&2
  exit 2
fi

if [[ "$DRY_RUN" != "1" ]]; then
  test -d "$DATA_DIR"
  test -f "$DATA_ROOT/data/READY.json"
  test -d "$BASE_MODEL_DIR"
  test -f "$TRAINER"
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-1}"
export NCCL_IBEXT_DISABLE="${NCCL_IBEXT_DISABLE:-1}"
export NCCL_IB_TIMEOUT="${NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}"
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-mlx5_ib0:1}"
export UCX_TLS="${UCX_TLS:-rc}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export BBQ_ATTENTION_IMPL="${BBQ_ATTENTION_IMPL:-flex}"
export BBQ_FLEX_BLOCK_SIZE="${BBQ_FLEX_BLOCK_SIZE:-128}"
export XLLM_DISABLE_COMPILED_FLEX_ATTENTION="${XLLM_DISABLE_COMPILED_FLEX_ATTENTION:-0}"
export BBQ_RECTIFIER_AUDIT="${BBQ_RECTIFIER_AUDIT:-0}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton-${RUN_NAME}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor-${RUN_NAME}}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-$RUN_NAME}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
export WANDB_DIR="${WANDB_DIR:-$SAVE/wandb}"

if [[ "$LOG_WANDB" == "true" ]]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
else
  export WANDB_MODE="${WANDB_MODE:-disabled}"
fi

if [[ "$DRY_RUN" != "1" ]]; then
  TORCHLIB="$($PYTHON -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
  export LD_LIBRARY_PATH="${TORCHLIB}:${LD_LIBRARY_PATH:-}"
  mkdir -p "$SAVE" "$WANDB_DIR"
fi

cd "$SOURCE_ROOT"

COMMAND=(srun -u --label --kill-on-bad-exit=1 "$PYTHON" -u "$TRAINER" \
  --model k2v3-7B --model.rope_type default --model.rope_base 10000000 \
  --model.rope_head_dim 128 --model.rope_scaling_factor 1.0 \
  --model.rope_original_max_position_embeddings 0 --model.rope_attention_factor 1.0 \
  --model.rope_beta_fast 32.0 --model.rope_beta_slow 1.0 --model.rope_truncate true \
  --model.chunk_size 64 --model.fused_block false --model.layerwise_ckpt true \
  --model.rectifier_type "$RECTIFIER_TYPE" --model.rectifier_rank 256 --model.rectifier_seed 42 \
  --model.confidence_head_alpha "$CONFIDENCE_ALPHA" \
  --model.confidence_head_with_rectifier true \
  --model.confidence_head_detach_features true \
  --model.confidence_head_seed 42 \
  --model.lora_rank "$LORA_RANK" "${LORA_INIT_ARGS[@]}" \
  --model.lora_alpha "$LORA_ALPHA" --model.lora_dropout 0.0 \
  --model.lora_targets wq,wk,wv,wo,fc1,fc2,fc3 --model.lora_skip_layer_ids "$LORA_SKIP_LAYER_IDS" \
  --model.lora_freeze_base true --model.lora_train_bias none \
  --base_model_dir "$BASE_MODEL_DIR" --base_model_load_optimizer false \
  --blockdiff.enabled true --blockdiff.block_size 8 --blockdiff.block_size_choices 8 \
  --blockdiff.block_size_schedule staged --blockdiff.reset_optimizer_each_stage true \
  --blockdiff.noise uniform --blockdiff.noise_iteration_offset 0 --blockdiff.loss_auto_balance false \
  --blockdiff.forward_kl_weight 0.0 --blockdiff.backward_kl_weight 0.0 --blockdiff.tv_loss_weight 1.0 \
  --blockdiff.tv_loss_type position_decay --blockdiff.ce_alpha_scale 1.0 --blockdiff.ce_alpha 0.0 \
  --blockdiff.ce_target label --blockdiff.alpha_balance_kl active --blockdiff.kl_position_weight_gamma 0.0 \
  --blockdiff.kl_teacher_base_model true --blockdiff.selective_logits_chunk_size 256 \
  --blockdiff.checkpoint_kl_loss true \
  --iter_type arrow --iter_arrow.data_dir "$DATA_DIR" \
  --iter_arrow.shuffle_shards false --iter_arrow.shuffle_seed 42 \
  --tokenizer.path "$TOKENIZER_PATH" --tokenizer.type huggingface \
  --seq_len 4096 --batch_size 2 --gradient_accumulation_steps 1 \
  --steps "$STEPS" --seed 42 --dtype bf16 --deterministic false \
  --context_parallel_size 1 --model_parallel_size 1 --fully_sharded_size 64 \
  --reshard_after_forward false --forward_prefetch false \
  --optim.lr 5e-5 --optim.scheduler constant --optim.warmup 100 \
  --optim.lr_init_ratio 0.0001 --optim.lr_end_ratio 1.0 \
  --optim.beta1 0.9 --optim.beta2 0.95 --optim.epsilon 1e-8 \
  --optim.clip 1.0 --optim.weight_decay 0.0 \
  --nccl_timeout 1800 --cluster_check_level -1 --sync_check_freq 0 --gc_collect_freq 1000 \
  --valid.tasks_str '' --valid.tasks_root_dir '' --valid.ppl_files_str '' \
  --async_eval_ngpus 0 --eval_freq -1 \
  --log_freq 1 --dump_freq 0 --checkpoint_steps "$CHECKPOINT_STEPS" \
  --keep_n_last_checkpoints -1 --async_checkpointing false --save_optimizer_state true \
  --log_wandb "$LOG_WANDB" --wandb_project "$WANDB_PROJECT" \
  --wandb_name "${WANDB_NAME_PREFIX}${RUN_NAME}" \
  --disable_workers_print true --dump_dir "$SAVE")
# W&B entity only when set: an empty --wandb_entity would override the user's W&B default
[[ -n "${WANDB_ENTITY}" ]] && COMMAND+=(--wandb_entity "${WANDB_ENTITY}")

if [[ "$DRY_RUN" == "1" ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  exec "${COMMAND[@]}"
fi
