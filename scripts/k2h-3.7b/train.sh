#!/usr/bin/env bash
# K2-Horizon 3.7B Uno-Plus training: fixed block size 8, position-weighted TV loss (w_j = exp(-j/7)),
# vanilla causal head + confidence head, LoRA on 18 of 36 layers (skip ids below). 8 nodes x 8 GPUs, GBS 128.
#
# This launcher intentionally leaves site-specific Slurm account, partition,
# and QoS unset. Pass them at sbatch time if your cluster requires them.
#
# Required:
#   BASE_MODEL_DIR=/path/to/native/xllm/3.7b/base
#
# Example:
#   sbatch --export=ALL,BASE_MODEL_DIR=/path/to/native/xllm/3.7b/base \
#     scripts/k2h-3.7b/train.sh

#SBATCH --job-name=k2h37b-uno-plus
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

PYTHON="${PYTHON:-python}"
TRAINER="${TRAINER:-${REPO_ROOT}/train_dense.py}"
DRY_RUN="${BBQ_DRY_RUN:-0}"
JOB_ID="${SLURM_JOB_ID:-local}"

BBQ_OT_ROOT="${BBQ_OT_ROOT:-}"
DATA_ROOT="${DATA_ROOT:-${BBQ_OT_ROOT:+${BBQ_OT_ROOT}/arrow_4k}}"
DATA_DIR="${DATA_DIR:-${DATA_ROOT:+${DATA_ROOT}/data/shards}}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-${K2H37B_BASE_MODEL_DIR:-}}"
TOKENIZER_PATH="${TOKENIZER_PATH:-IFM/K2-Horizon-3.7B}"
SAVE_ROOT="${SAVE_ROOT:-}"

: "${DATA_DIR:?Set DATA_ROOT or DATA_DIR}"
: "${BASE_MODEL_DIR:?Set BASE_MODEL_DIR}"
: "${SAVE_ROOT:?Set SAVE_ROOT}"

MODEL_NAME="${MODEL_NAME:-k2v3-4B}"
ROPE_TYPE="${ROPE_TYPE:-default}"
ROPE_BASE="${ROPE_BASE:-10000000}"
ROPE_HEAD_DIM="${ROPE_HEAD_DIM:-128}"
RECTIFIER_TYPE="${RECTIFIER_TYPE:-vanilla}"
LORA_RANK="${LORA_RANK:-128}"
# LoRA on 18 of 36 layers: these 18 layers keep the frozen base weights (the released adapters use the same ids).
LORA_SKIP_LAYER_IDS="${LORA_SKIP_LAYER_IDS:-1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,32,33}"
LORA_ALPHA="${LORA_ALPHA:-2048}"
CONFIDENCE_ALPHA="${CONFIDENCE_ALPHA:-1.0}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
MICRO_BATCH="${MICRO_BATCH:-1}"

MODE="${MODE:-train}"  # train or bench
case "${MODE}" in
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
    echo "MODE must be train or bench; got ${MODE}" >&2
    exit 2
    ;;
esac

WANDB_PROJECT="${WANDB_PROJECT:-Jacobi-Diffusion}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
RUN_NAME="${RUN_NAME:-k2h37b-uno-plus-lora-b8pos-${RECTIFIER_TYPE}-r${LORA_RANK}-gbs${GLOBAL_BATCH_SIZE}-${JOB_ID}}"
SAVE="${SAVE:-${SAVE_ROOT}/${RUN_NAME}}"

: "${BASE_MODEL_DIR:?Set BASE_MODEL_DIR to the converted native xLLM 3.7B checkpoint}"

NODES="${SLURM_JOB_NUM_NODES:-${NODES:-8}}"
WORLD=$((NODES * 8))
if (( GLOBAL_BATCH_SIZE % (WORLD * MICRO_BATCH) != 0 )); then
  echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} is not divisible by WORLD*MICRO_BATCH=$((WORLD * MICRO_BATCH))" >&2
  exit 2
fi
GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / (WORLD * MICRO_BATCH)))

if [[ -n "${SLURM_NTASKS:-}" && "${SLURM_NTASKS}" -ne "${WORLD}" ]]; then
  echo "Expected ${WORLD} Slurm tasks; got ${SLURM_NTASKS}" >&2
  exit 2
fi

if [[ "${RECTIFIER_TYPE}" != "vanilla" ]]; then
  echo "This launcher is pinned to vanilla rectifier; got RECTIFIER_TYPE=${RECTIFIER_TYPE}" >&2
  exit 2
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  test -f "${TRAINER}"
  test -d "${DATA_DIR}"
  test -f "${DATA_ROOT}/data/READY.json"
  test -d "${BASE_MODEL_DIR}"
  if [[ ! -d "${BASE_MODEL_DIR}/full_model.tp00" && ! -f "${BASE_MODEL_DIR}/READY" ]]; then
    echo "BASE_MODEL_DIR does not look like an xLLM native checkpoint: ${BASE_MODEL_DIR}" >&2
    exit 2
  fi
  if [[ "${TOKENIZER_PATH}" == /* || "${TOKENIZER_PATH}" == ./* || "${TOKENIZER_PATH}" == ../* ]]; then
    test -d "${TOKENIZER_PATH}"
  fi
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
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
export WANDB_RUN_ID="${WANDB_RUN_ID:-${RUN_NAME}}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
export WANDB_DIR="${WANDB_DIR:-${SAVE}/wandb}"

if [[ "${LOG_WANDB}" == "true" ]]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
else
  export WANDB_MODE="${WANDB_MODE:-disabled}"
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  TORCHLIB="$("${PYTHON}" -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
  export LD_LIBRARY_PATH="${TORCHLIB}:${LD_LIBRARY_PATH:-}"
  mkdir -p "${SAVE}" "${WANDB_DIR}"
fi

cd "${REPO_ROOT}"

COMMAND=(srun -u --label --kill-on-bad-exit=1
  --nodes="${NODES}" --ntasks="${WORLD}" --ntasks-per-node=8
  --gpus-per-node=8 --cpus-per-task=12 --cpu-bind=cores --gpu-bind=none
  "${PYTHON}" -u "${TRAINER}"
  --model "${MODEL_NAME}" --model.rope_type "${ROPE_TYPE}" --model.rope_base "${ROPE_BASE}"
  --model.rope_head_dim "${ROPE_HEAD_DIM}" --model.rope_scaling_factor 1.0
  --model.rope_original_max_position_embeddings 0 --model.rope_attention_factor 1.0
  --model.rope_beta_fast 32.0 --model.rope_beta_slow 1.0 --model.rope_truncate true
  --model.chunk_size 64 --model.fused_block false --model.layerwise_ckpt false
  --model.rectifier_type "${RECTIFIER_TYPE}" --model.rectifier_rank 256 --model.rectifier_seed 42
  --model.confidence_head_alpha "${CONFIDENCE_ALPHA}"
  --model.confidence_head_with_rectifier true
  --model.confidence_head_detach_features true
  --model.confidence_head_seed 42
  --model.lora_rank "${LORA_RANK}" --model.lora_alpha "${LORA_ALPHA}" --model.lora_dropout 0.0
  --model.lora_targets wq,wk,wv,wo,fc1,fc2,fc3 --model.lora_skip_layer_ids "$LORA_SKIP_LAYER_IDS"
  --model.lora_freeze_base true --model.lora_train_bias none
  --base_model_dir "${BASE_MODEL_DIR}" --base_model_load_optimizer false
  --blockdiff.enabled true --blockdiff.block_size 8 --blockdiff.block_size_choices 8
  --blockdiff.block_size_schedule staged --blockdiff.reset_optimizer_each_stage true
  --blockdiff.noise uniform --blockdiff.noise_iteration_offset 0 --blockdiff.loss_auto_balance false
  --blockdiff.forward_kl_weight 0.0 --blockdiff.backward_kl_weight 0.0 --blockdiff.tv_loss_weight 1.0
  --blockdiff.tv_loss_type position_decay --blockdiff.ce_alpha_scale 1.0 --blockdiff.ce_alpha 0.0
  --blockdiff.ce_target label --blockdiff.alpha_balance_kl active --blockdiff.kl_position_weight_gamma 0.0
  --blockdiff.kl_teacher_base_model true --blockdiff.selective_logits_chunk_size 256
  --blockdiff.checkpoint_kl_loss false
  --iter_type arrow --iter_arrow.data_dir "${DATA_DIR}"
  --iter_arrow.shuffle_shards false --iter_arrow.shuffle_seed 42
  --tokenizer.path "${TOKENIZER_PATH}" --tokenizer.type huggingface
  --seq_len 4096 --batch_size "${MICRO_BATCH}" --gradient_accumulation_steps "${GRAD_ACCUM}"
  --steps "${STEPS}" --seed 42 --dtype bf16 --deterministic false
  --context_parallel_size 1 --model_parallel_size 1 --fully_sharded_size "${WORLD}"
  --reshard_after_forward false --forward_prefetch false
  --optim.lr 5e-5 --optim.scheduler constant --optim.warmup 100
  --optim.lr_init_ratio 0.0001 --optim.lr_end_ratio 1.0
  --optim.beta1 0.9 --optim.beta2 0.95 --optim.epsilon 1e-8
  --optim.clip 1.0 --optim.weight_decay 0.0
  --nccl_timeout 1800 --cluster_check_level -1 --sync_check_freq 0 --gc_collect_freq 1000
  --valid.tasks_str '' --valid.tasks_root_dir '' --valid.ppl_files_str ''
  --async_eval_ngpus 0 --eval_freq -1
  --log_freq 1 --dump_freq 0 --checkpoint_steps "${CHECKPOINT_STEPS}"
  --keep_n_last_checkpoints -1 --async_checkpointing false --save_optimizer_state true
  --log_wandb "${LOG_WANDB}" --wandb_project "${WANDB_PROJECT}"
  --wandb_name "${RUN_NAME}"
  --disable_workers_print true --dump_dir "${SAVE}")
# W&B entity only when set: an empty --wandb_entity would override the user's W&B default
[[ -n "${WANDB_ENTITY}" ]] && COMMAND+=(--wandb_entity "${WANDB_ENTITY}")

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'nodes=%s world=%s micro_batch=%s grad_accum=%s global_batch=%s\n' \
    "${NODES}" "${WORLD}" "${MICRO_BATCH}" "${GRAD_ACCUM}" "${GLOBAL_BATCH_SIZE}"
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  exec "${COMMAND[@]}"
fi
