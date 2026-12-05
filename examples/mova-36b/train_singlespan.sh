#!/usr/bin/env bash
# MoVA 36B single-span training on input-aligned OpenThoughts Arrow shards.
# Activate the required xLLM runtime before submission. Pass site-specific
# Slurm account, partition, and QoS through sbatch rather than this file.
# Required environment: MOVA_BASE_MODEL_DIR, MOVA_TOKENIZER_DIR,
# MOVA_DATA_DIR, MOVA_SAVE_DIR.

#SBATCH --job-name=mova-ot3-arrow-ss
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

# Locate the duo3 checkout. Under sbatch, BASH_SOURCE is Slurm's spool copy
# of this script (/var/spool/slurmd/jobN/slurm_script), so fall back to the
# submit directory (or its parent, for submissions from scripts/). An explicit
# DUO3_ROOT wins over both and must be a valid checkout. (MOVA_SRC is not used:
# an older env.sh exports it for a different checkout.)
resolve_duo3_root() {
  local marker="trainers/mova" candidate
  if [[ -n "${DUO3_ROOT:-}" ]]; then
    candidate="${DUO3_ROOT}"
    if [[ ! -d "${candidate}/${marker}" ]]; then
      echo "DUO3_ROOT=${candidate} does not contain ${marker}" >&2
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
  echo "Cannot locate the duo3 checkout (no ${marker} next to this script" \
    "or under SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset}); set DUO3_ROOT" >&2
  return 1
}
DUO3_ROOT="$(resolve_duo3_root)"
: "${MOVA_BASE_MODEL_DIR:?Set MOVA_BASE_MODEL_DIR}"
: "${MOVA_TOKENIZER_DIR:?Set MOVA_TOKENIZER_DIR}"
: "${MOVA_DATA_DIR:?Set MOVA_DATA_DIR to the Arrow shard directory}"
: "${MOVA_SAVE_DIR:?Set MOVA_SAVE_DIR}"

MOVA_PYTHON="${MOVA_PYTHON:-python}"
MOVA_STEPS="${MOVA_STEPS:-9375}"
MOVA_RUN_UNTIL_STEP="${MOVA_RUN_UNTIL_STEP:-}"
MOVA_DUMP_FREQ="${MOVA_DUMP_FREQ:-1000}"
MOVA_RESUME="${MOVA_RESUME:-false}"
MOVA_LOG_WANDB="${MOVA_LOG_WANDB:-false}"
MOVA_DRY_RUN="${MOVA_DRY_RUN:-0}"
MOVA_REQUIRE_COMPLETE_DATA="${MOVA_REQUIRE_COMPLETE_DATA:-true}"
MOVA_DISABLE_CHECKPOINTING="${MOVA_DISABLE_CHECKPOINTING:-false}"
MOVA_RESTORE_DATALOADER_POSITION="${MOVA_RESTORE_DATALOADER_POSITION:-${MOVA_REQUIRE_COMPLETE_DATA}}"
MOVA_ARROW_ROOT="${MOVA_ARROW_ROOT:-$(dirname "${MOVA_DATA_DIR}")}"
MOVA_EXPECTED_ROWS="${MOVA_EXPECTED_ROWS:-}"
MOVA_EXPECTED_SEQ_LEN="${MOVA_EXPECTED_SEQ_LEN:-16384}"
MOVA_MIN_ARROW_SHARDS="${MOVA_MIN_ARROW_SHARDS:-1}"
NODES="${SLURM_JOB_NUM_NODES:-${MOVA_NODES:-8}}"
WORLD=$((NODES * 8))
TP=2
DP=$((WORLD / TP))
GBS=128
MB=1
FSDP=16

if (( NODES < 1 || WORLD % TP != 0 || DP % FSDP != 0 || GBS % (DP * MB) != 0 )); then
  echo "Incompatible parallelism for TP=2, FSDP=16, GBS=128" >&2
  exit 2
fi
if [[ -n "${SLURM_NTASKS:-}" && "${SLURM_NTASKS}" -ne "${WORLD}" ]]; then
  echo "Expected ${WORLD} Slurm tasks; got ${SLURM_NTASKS}" >&2
  exit 2
fi
GA=$((GBS / (DP * MB)))

if [[ -n "${MOVA_EXTRA_PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${DUO3_ROOT}:${MOVA_EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
else
  export PYTHONPATH="${DUO3_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [[ -n "${MOVA_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${MOVA_EXTRA_LD_LIBRARY_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export ENABLE_FLASH_ATTENTION_3=TRUE
export MOVA_COMPILE_FLEX_ATTENTION=1
export MOVA_LORA_SPARSE_MASK_COMPUTE=1
export MOVA_LORA_GROUPED_BACKEND=padded
export MOVA_LORA_PADDED_GROUP_CHUNK=12
export MOVA_LORA_PADDED_SORT_GROUPS=0
export CUDA_DEVICE_MAX_CONNECTIONS=32
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
if [[ "${MOVA_LOG_WANDB}" == false ]]; then
  export WANDB_MODE=disabled
fi

command=(
  "${MOVA_PYTHON}" -u "${DUO3_ROOT}/trainers/mova/train_mova_xllm_lora_sharded.py"
  --model k2mova-36B-a4B
  --base_model_dir "${MOVA_BASE_MODEL_DIR}" --base_model_load_optimizer false
  --context_parallel_size 1 --model_parallel_size "${TP}" --fully_sharded_size "${FSDP}"
  --iter_type arrow --data "${MOVA_DATA_DIR}"
  --arrow_shuffle_shards false --arrow_shuffle_seed 42
  --tokenizer.type huggingface --tokenizer.path "${MOVA_TOKENIZER_DIR}"
  --steps "${MOVA_STEPS}" --seed 42 --dtype bf16
  --model.head_dim 128 --model.rope_head_dim 128 --model.rope_base 10000000
  --model.efficient_attn flash --model.moe_expert_backend te --model.mova_backend te
  --model.moe_permutation_backend torch --model.moe_router_bias true
  --model.moe_router_bias_update_rate 1e-3 --model.apply_attn_gate true
  --model.attn_gate_func softplus --model.chunk_size 2048 --model.fused_block false
  --model.memory_efficient_norm false --model.layerwise_ckpt true
  --model.layerwise_ckpt_skip_interval 3
  --model.recompute_cema false --model.recompute_q false --model.recompute_v false
  --model.recompute_attention false --model.recompute_awk false
  --model.recompute_fc1_out false --model.recompute_fc3_out false
  --model.recompute_logits false --model.recompute_router false
  --model.init_mode gaussian --model.init_std 0.01 --model.init_logits_std 0.01
  --model.dropout 0.0 --model.hidden_dropout 0.0 --model.attention_dropout 0.0
  --model.lora_rank 128 --model.lora_alpha 2048 --model.lora_dropout 0.0
  --model.lora_targets wq,wk,wv,wo,fc1,fc2,fc3
  --model.lora_freeze_base true --model.lora_train_bias none
  --blockdiff.enabled true --blockdiff.block_size 2 --blockdiff.block_size_choices 2,4,8
  --blockdiff.block_size_schedule staged --blockdiff.reset_optimizer_each_stage true
  --blockdiff.freeze_router_bias true --blockdiff.block_size_choice_seed 42
  --blockdiff.noise uniform --blockdiff.tv_loss_weight 1.0
  --blockdiff.sparse_block_mask true --blockdiff.hybrid_flash_flex_attention false
  --blockdiff.compile_flex_attention true --blockdiff.separate_full_blocks true
  --blockdiff.fixed_padded_seq_len 16384 --blockdiff.selective_logits_chunk_size 2048
  --blockdiff.checkpoint_kl_loss true --blockdiff.profile_cuda_every_steps 5
  --batch_size "${MB}" --gradient_accumulation_steps "${GA}"
  --optimizer_global_batch_size "${GBS}" --seq_len 16384
  --multi_segments false --deterministic false
  --forward_prefetch true --fp32_reduce_scatter true --reshard_after_forward true
  --optim.lr 5e-5 --optim.warmup 68 --optim.scheduler constant
  --optim.lr_init_ratio 0.0001 --optim.beta1 0.9 --optim.beta2 0.95
  --optim.weight_decay 0.0 --optim.epsilon 1e-8 --optim.clip 1.0
  --gc_collect_freq 1000 --sync_check_freq 0 --cluster_check_level 1
  --nccl_timeout 900 --log_freq 1 --step_timing_freq 1
  --dump_freq "${MOVA_DUMP_FREQ}" --checkpoint_interval_seconds 0
  --checkpoint_calibration_steps 20 --async_checkpointing false
  --disable_checkpointing "${MOVA_DISABLE_CHECKPOINTING}" --save_optimizer_state true
  --resume_from_checkpoint "${MOVA_RESUME}" --restore_dataloader_position "${MOVA_RESTORE_DATALOADER_POSITION}"
  --eval_freq -1 --keep_n_last_checkpoints 3
  --keep_eval_checkpoints false --async_eval_ngpus -1
  --disable_workers_print true --log_wandb "${MOVA_LOG_WANDB}"
  --dump_dir "${MOVA_SAVE_DIR}"
)
if [[ -n "${MOVA_RUN_UNTIL_STEP}" ]]; then
  command+=(--run_until_step "${MOVA_RUN_UNTIL_STEP}")
fi

if [[ "${MOVA_DRY_RUN}" == 1 ]]; then
  printf 'nodes=%s world=%s dp=%s ga=%s\n' "${NODES}" "${WORLD}" "${DP}" "${GA}"
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

: "${SLURM_JOB_ID:?Submit with sbatch}"
test -f "${DUO3_ROOT}/trainers/mova/train_mova_xllm_lora_sharded.py"
test -f "${MOVA_BASE_MODEL_DIR}/READY"
test -d "${MOVA_TOKENIZER_DIR}"
test -d "${MOVA_DATA_DIR}"
shopt -s nullglob
arrow_shards=("${MOVA_DATA_DIR}"/*.arrow)
if (( ${#arrow_shards[@]} < MOVA_MIN_ARROW_SHARDS )); then
  echo "Expected at least ${MOVA_MIN_ARROW_SHARDS} Arrow shards in ${MOVA_DATA_DIR}; found ${#arrow_shards[@]}" >&2
  exit 2
fi
if [[ "${MOVA_REQUIRE_COMPLETE_DATA}" == true ]]; then
  test -f "${MOVA_ARROW_ROOT}/COMPLETED"
  if [[ -n "${MOVA_EXPECTED_ROWS}" ]]; then
    test "$(jq -r .rows_emitted "${MOVA_ARROW_ROOT}/manifest.json")" -eq "${MOVA_EXPECTED_ROWS}"
  fi
  if [[ -n "${MOVA_EXPECTED_SEQ_LEN}" ]]; then
    test "$(jq -r .seq_len "${MOVA_ARROW_ROOT}/manifest.json")" -eq "${MOVA_EXPECTED_SEQ_LEN}"
  fi
fi
if [[ "${MOVA_RESUME}" == false && -e "${MOVA_SAVE_DIR}/config.json" ]]; then
  echo "Refusing to overwrite an existing training run: ${MOVA_SAVE_DIR}" >&2
  exit 2
fi
cd "${DUO3_ROOT}"
"${MOVA_PYTHON}" -c 'from xllm.data.iterator.mova_arrow import MoVAArrowIterator; from xllm.modules.multihead_attention import HybridFlashFlexMask'
mkdir -p "${MOVA_SAVE_DIR}"

srun -u --nodes="${NODES}" --ntasks="${WORLD}" --ntasks-per-node=8 \
  --gpus-per-node=8 --cpus-per-task=16 --cpu-bind=cores --gpu-bind=none \
  --exact --exclusive --mem=0 --kill-on-bad-exit=1 bash -c '
    cache_root="${TMPDIR:-/tmp}/mova-${SLURM_JOB_ID}/rank-${SLURM_PROCID}"
    export TORCHINDUCTOR_CACHE_DIR="${cache_root}/inductor"
    export TRITON_CACHE_DIR="${cache_root}/triton"
    export PYTORCH_KERNEL_CACHE_PATH="${cache_root}/kernel"
    export TORCH_EXTENSIONS_DIR="${cache_root}/extensions"
    mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" \
      "${PYTORCH_KERNEL_CACHE_PATH}" "${TORCH_EXTENSIONS_DIR}"
    exec "$@"
  ' bash "${command[@]}"
