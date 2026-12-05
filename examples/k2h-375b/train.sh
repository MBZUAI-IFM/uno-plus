#!/usr/bin/env bash
# K2-Horizon-375B-A23B multi-span block-diffusion LoRA training on input-aligned
# Arrow shards (same objective and recipe as examples/mova-36b/train.sh).
# Activate the required xLLM runtime before submission. Pass site-specific
# Slurm account, partition, and QoS through sbatch rather than this file.
# Required environment: K2H_BASE_MODEL_DIR (from tools/convert_hf_k2h375b_to_xllm.py
# with --tp-size = K2H_TP), K2H_TOKENIZER_DIR, K2H_DATA_DIR, K2H_SAVE_DIR.
# Generic knobs shared with the MoVA launcher keep their MOVA_* names
# (MOVA_GROUPED_MM, MOVA_PRECOMPILE, MOVA_COMPILE_CACHE_DIR, ...).

#SBATCH --job-name=k2h375b-ot3-arrow
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

# Locate the duo3 checkout. Under sbatch, BASH_SOURCE is Slurm's spool copy
# of this script (/var/spool/slurmd/jobN/slurm_script), so fall back to the
# submit directory (or its parent, for submissions from scripts/). An explicit
# DUO3_ROOT wins over both and must be a valid checkout. (MOVA_SRC is not used:
# an older env.sh exports it for a different checkout.)
resolve_duo3_root() {
  local marker="trainers/k2h375b" candidate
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
: "${K2H_BASE_MODEL_DIR:?Set K2H_BASE_MODEL_DIR}"
: "${K2H_TOKENIZER_DIR:?Set K2H_TOKENIZER_DIR}"
: "${K2H_DATA_DIR:?Set K2H_DATA_DIR to the Arrow shard directory}"
: "${K2H_SAVE_DIR:?Set K2H_SAVE_DIR}"

MOVA_PYTHON="${K2H_PYTHON:-${MOVA_PYTHON:-python}}"
K2H_STEPS="${K2H_STEPS:-9375}"
K2H_RUN_UNTIL_STEP="${K2H_RUN_UNTIL_STEP:-}"
K2H_DUMP_FREQ="${K2H_DUMP_FREQ:-1000}"
# K2H_CHECKPOINT_STEPS: explicit comma-separated save steps (overrides dump_freq
# for choosing save steps; empty = use K2H_DUMP_FREQ).
K2H_CHECKPOINT_STEPS="${K2H_CHECKPOINT_STEPS:-}"
# K2H_KEEP_N_LAST (default 3): rolling number of newest checkpoints kept. With
# XLLM_KEEP_LAST_EXCLUDES_PERIODIC=1 (exported to the trainer) the rolling count skips the
# permanently kept multiples of K2H_KEEP_CKPT_EVERY instead of including them.
# K2H_KEEP_CKPT_EVERY (default -1 = off): also keep every checkpoint whose step is a
# multiple of this, on top of the rolling keep-last-3. Must be a multiple of K2H_DUMP_FREQ.
K2H_RESUME="${K2H_RESUME:-false}"
K2H_LOG_WANDB="${K2H_LOG_WANDB:-false}"
# wandb entity/project. Auth comes from ~/.netrc or WANDB_API_KEY. Override to retarget a run.
K2H_WANDB_ENTITY="${K2H_WANDB_ENTITY:-mbzuai-llm}"
K2H_WANDB_PROJECT="${K2H_WANDB_PROJECT:-k2h375b-lora}"
K2H_DRY_RUN="${K2H_DRY_RUN:-0}"
# Block-size curriculum (MoVA recipe: staged 2 -> 4 -> 8).
K2H_BLOCK_SIZE="${K2H_BLOCK_SIZE:-2}"
K2H_BLOCK_SIZE_CHOICES="${K2H_BLOCK_SIZE_CHOICES:-2,4,8}"
# MOVA_PRECOMPILE=1 compiles the hybrid FlexAttention kernel for every
# (total_len, split_len) shape the run can produce before the first step, so a
# restart does not stall all ranks on one rank compiling a new shape mid-run.
# Pairs well with MOVA_COMPILE_CACHE_DIR, which makes the warmup a cache read.
case "${MOVA_PRECOMPILE:-0}" in
  1|true) PRECOMPILE_FLEX_SHAPES=true ;;
  0|false) PRECOMPILE_FLEX_SHAPES=false ;;
  *) echo "MOVA_PRECOMPILE must be 0/1/true/false" >&2; exit 2 ;;
esac
NODES="${SLURM_JOB_NUM_NODES:-${K2H_NODES:-16}}"
WORLD=$((NODES * 8))
# Tensor-parallel width = expert-parallel width (xLLM partitions the routed experts
# over the TP group). TP=8 keeps the expert all-to-all inside one node. Base and run
# checkpoints are TP-specific: the base must be converted with
# tools/convert_hf_k2h375b_to_xllm.py --tp-size ${K2H_TP}.
TP="${K2H_TP:-8}"
DP=$((WORLD / TP))
# MB is rows per microbatch, GA is microbatches per step. They are not
# interchangeable for throughput: the FSDP parameter all-gather happens once per
# microbatch and NCCL is ~81% of a micro-batch, so trading microbatches for
# wider microbatches (MB up, GA down) cuts collectives at constant GBS, while
GBS="${K2H_GBS:-128}"
MB="${K2H_MB:-1}"
# build.py computes
#   replicated_size = data_parallel_size // fully_sharded_size
#   strategy = FULL_SHARD if replicated_size == 1 else HYBRID_SHARD
# The FP32 frozen base is ~1.5 TB, i.e. ~190 GB per TP rank before FSDP, so it has
# to be sharded across every DP rank: the default is FULL_SHARD over all DP ranks
# (16 nodes x TP8 -> 16-way, ~12 GB of base per GPU).
FSDP="${FULLY_SHARDED_SIZE:-${DP}}"

if (( NODES < 1 || DP % FSDP != 0 || GBS % (DP * MB) != 0 )); then
  echo "Incompatible node count for TP=${TP}, FSDP=${FSDP}, GBS=${GBS}, MB=${MB}" >&2
  exit 2
fi
if [[ -n "${SLURM_NTASKS:-}" && "${SLURM_NTASKS}" -ne "${WORLD}" ]]; then
  echo "Expected ${WORLD} Slurm tasks; got ${SLURM_NTASKS}" >&2
  exit 2
fi
GA=$((GBS / (DP * MB)))

export PYTHONPATH="${DUO3_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
# xllm/modules/fused_ops/attention/flash.py hard-imports flash_attn_3._C whenever
# ENABLE_FLASH_ATTENTION_3 is true, so an absent (Hopper-only) flash-attn-3
# package would abort the run at import time. Probe with the same interpreter
# that trains, and only select FA3 when its kernels really register; otherwise
# leave the variable unset so flash.py falls back to the flash-attn 2 kernels.
# torch must be imported first: flash_attn_3._C links against libc10, which only
# torch puts on the loader path.
if "${MOVA_PYTHON}" -c 'import torch, flash_attn_3._C; torch.ops.flash_attn_3.fwd' >/dev/null 2>&1; then
  export ENABLE_FLASH_ATTENTION_3=TRUE
  echo "flash-attn 3 available: ENABLE_FLASH_ATTENTION_3=${ENABLE_FLASH_ATTENTION_3}" >&2
else
  unset ENABLE_FLASH_ATTENTION_3
  echo "flash-attn 3 unavailable: falling back to flash-attn 2 kernels" >&2
fi
export MOVA_COMPILE_FLEX_ATTENTION=1
export MOVA_LORA_SPARSE_MASK_COMPUTE=1
export MOVA_LORA_GROUPED_BACKEND=padded
export MOVA_LORA_PADDED_GROUP_CHUNK=12
export MOVA_LORA_PADDED_SORT_GROUPS=0
export CUDA_DEVICE_MAX_CONNECTIONS=32
# Opt-in CPU launch-overhead cuts (default 0 = unchanged; see xllm/launch_opts.py):
#   MOVA_GROUPED_MM=1     grouped GEMMs (experts, values, value LoRA) as one
#                         torch._grouped_mm kernel each, device-side offsets
#   MOVA_FAST_PERMUTE=1   dispatch/combine permutes with gather backwards (no index_add_)
#   MOVA_PROFILE_SCOPES=1 per-module record_function scopes in the profiled step
for flag in MOVA_GROUPED_MM MOVA_FAST_PERMUTE MOVA_PROFILE_SCOPES; do
  case "${!flag:-0}" in
    0|1) export "${flag}=${!flag:-0}" ;;
    *) echo "${flag} must be 0 or 1" >&2; exit 2 ;;
  esac
done
if [[ "${MOVA_GROUPED_MM}" == 1 ]]; then
  export MOVA_LORA_GROUPED_BACKEND=torch
fi
echo "launch opts: GROUPED_MM=${MOVA_GROUPED_MM} FAST_PERMUTE=${MOVA_FAST_PERMUTE} PROFILE_SCOPES=${MOVA_PROFILE_SCOPES} lora_grouped_backend=${MOVA_LORA_GROUPED_BACKEND}" >&2
# MOVA_NCCL_TUNING=1 (opt-in): NCCL/ProcessGroupNCCL settings that change
# scheduling, not math. Unset = NCCL defaults, as before.
if [[ "${MOVA_NCCL_TUNING:-0}" == 1 ]]; then
  export TORCH_NCCL_AVOID_RECORD_STREAMS=1
  export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
  echo "NCCL tuning: TORCH_NCCL_AVOID_RECORD_STREAMS=1 NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION}" >&2
fi
export PYTORCH_ALLOC_CONF="${ALLOC_CONF:-expandable_segments:True}"
if [[ "${NCCL_DESYNC_DEBUG:-0}" == "1" ]]; then
  export TORCH_NCCL_DESYNC_DEBUG=INFO
  export TORCH_NCCL_TRACE_BUFFER_SIZE=2000000
  export TORCH_NCCL_DUMP_ON_TIMEOUT=1
fi
export TOKENIZERS_PARALLELISM=false
if [[ "${K2H_LOG_WANDB}" == false ]]; then
  export WANDB_MODE=disabled
  WANDB_ARGS=""
else
  export WANDB_MODE="${WANDB_MODE:-online}"
  # set +u: these are optional and must not abort the launcher
  WANDB_ARGS="--wandb_entity ${K2H_WANDB_ENTITY} --wandb_project ${K2H_WANDB_PROJECT}"
fi

command=(
  "${MOVA_PYTHON}" -u "${DUO3_ROOT}/trainers/k2h375b/train_k2h375b_xllm_lora_sharded_multispan.py"
  --model k2moe-375B-a23B
  --base_model_dir "${K2H_BASE_MODEL_DIR}" --base_model_load_optimizer false
  --context_parallel_size 1 --model_parallel_size "${TP}" --fully_sharded_size "${FSDP}"
  --iter_type arrow --data "${K2H_DATA_DIR}"
  --arrow_shuffle_shards "${MOVA_ARROW_SHUFFLE:-false}" --arrow_shuffle_seed 42
  --tokenizer.type huggingface --tokenizer.path "${K2H_TOKENIZER_DIR}"
  --steps "${K2H_STEPS}" --seed 42 --dtype bf16
# K2-Horizon-375B: partial RoPE on 64 of 128 head dims with theta 1e7 (the preset
# says 5e5; the checkpoint was trained with 1e7), no attention gate, no q/k norm.
# The trainer checks these against the converted base's config.json.
  --model.head_dim 128 --model.rope_head_dim 64 --model.rope_base 10000000
  --model.efficient_attn flash --model.moe_expert_backend te
  --model.moe_permutation_backend torch --model.moe_router_bias true
  --model.moe_router_bias_update_rate 1e-3 --model.apply_attn_gate false
  --model.qknorm false --model.chunk_size 2048 --model.fused_block false
  --model.memory_efficient_norm false --model.layerwise_ckpt true
# should_checkpoint_transformer_layer returns (layer_id+1) % interval != 0, so
# interval=3 checkpoints 2 of every 3 layers; interval=1 checkpoints nothing.
# Recompute is a sizeable share of the step. Interval 1 did not fit in memory
# with a fixed 32768 padded length; with per-row length bucketing the retained
# activations are much smaller, so it is worth re-testing. Trades memory for compute.
  --model.layerwise_ckpt_skip_interval "${LAYERWISE_SKIP_INTERVAL:-3}"
# LAYERWISE_CKPT_EVERY=N (>0) instead checkpoints only every Nth layer, i.e. less
# recompute than interval 2 without going all the way to interval 1.
  --model.layerwise_ckpt_every "${LAYERWISE_CKPT_EVERY:-0}"
  --model.recompute_cema false --model.recompute_q false --model.recompute_v false
  --model.recompute_attention false --model.recompute_awk false
  --model.recompute_fc1_out false --model.recompute_fc3_out false
  --model.recompute_logits false --model.recompute_router false
  --model.init_mode gaussian --model.init_std 0.01 --model.init_logits_std 0.01
  --model.dropout 0.0 --model.hidden_dropout 0.0 --model.attention_dropout 0.0
  --model.lora_rank 128 --model.lora_alpha 2048 --model.lora_dropout 0.0
# K2-Horizon has no value experts, so per_expert vs shared only matters for the
# routed FFN experts: LORA_EXPERT_MODE=shared plus experts in LORA_TARGETS gives
# them one adapter per projection shared by all 192 experts of a layer.
  --model.lora_targets "${LORA_TARGETS:-wq,wk,wv,wo,fc1,fc2,fc3}"
  --model.lora_expert_mode "${LORA_EXPERT_MODE:-per_expert}"
  --model.lora_freeze_base true --model.lora_train_bias none
# true: frozen base weights become nested FSDP units so trainable LoRA elements
# (optimizer state, optim*.pt size) spread evenly over the FSDP shards instead
# of mostly landing on shard 0. Lowers peak memory but adds some per-step
# overhead. Changes the per-rank flat-param layout, so a non-DCP optimizer
# checkpoint only resumes with the setting it was written with.
  --model.lora_fsdp_nest_frozen "${LORA_FSDP_NEST_FROZEN:-false}"
  --blockdiff.enabled true --blockdiff.block_size "${K2H_BLOCK_SIZE}" --blockdiff.block_size_choices "${K2H_BLOCK_SIZE_CHOICES}"
  --blockdiff.block_size_schedule staged --blockdiff.reset_optimizer_each_stage true
# K2H_DRAFT_WINDOW (default 0 = off): context trimming; a noisy (draft) query only attends to
# prompt/clean keys at most this many positions back (inference FA3 window_size=(W, 0)).
  --blockdiff.draft_window "${K2H_DRAFT_WINDOW:-0}"
  --blockdiff.freeze_router_bias true --blockdiff.block_size_choice_seed 42
  --blockdiff.noise uniform --blockdiff.tv_loss_weight "${MOVA_TV_LOSS_WEIGHT:-1.0}"
  --blockdiff.router_kl_weight "${MOVA_ROUTER_KL_WEIGHT:-0}"
  --blockdiff.router_kl_temperature "${MOVA_ROUTER_KL_TEMPERATURE:-1.0}"
  --blockdiff.sparse_block_mask true --blockdiff.hybrid_flash_flex_attention true
  --blockdiff.compile_flex_attention true --blockdiff.separate_full_blocks true
  --blockdiff.fixed_padded_seq_len "${FIXED_PAD:-0}" --blockdiff.selective_logits_chunk_size 2048
  --blockdiff.checkpoint_kl_loss true --blockdiff.profile_cuda_every_steps 5 \
  --blockdiff.precompile_flex_shapes "${PRECOMPILE_FLEX_SHAPES}"
  --blockdiff.empty_cache_freq "${EMPTY_CACHE_FREQ:-30}" \
  --batch_size "${MB}" --gradient_accumulation_steps "${GA}"
  --optimizer_global_batch_size "${GBS}" --seq_len 16384
  --multi_segments false --deterministic false
  --forward_prefetch "${FORWARD_PREFETCH:-true}" --fp32_reduce_scatter true \
  --reshard_after_forward "${RESHARD_AFTER_FORWARD:-true}"
  --optim.lr 5e-5 --optim.warmup 68 --optim.scheduler constant
  --optim.lr_init_ratio 0.0001 --optim.beta1 0.9 --optim.beta2 0.95
  --optim.weight_decay 0.0 --optim.epsilon 1e-8 --optim.clip 1.0
  --gc_collect_freq 1000 --sync_check_freq 0 --cluster_check_level 1
  --nccl_timeout "${MOVA_NCCL_TIMEOUT:-900}" --log_freq 1 --step_timing_freq 1
  --dump_freq "${K2H_DUMP_FREQ}" --checkpoint_interval_seconds 0
  --checkpoint_calibration_steps 20 --async_checkpointing false
  --disable_checkpointing false --save_optimizer_state true
  --dcp_for_optimizer "${DCP_FOR_OPTIMIZER:-false}"
  --resume_from_checkpoint "${K2H_RESUME}" --restore_dataloader_position true
  --eval_freq -1 --keep_n_last_checkpoints "${K2H_KEEP_N_LAST:-3}" \
  --save_base_weights "${SAVE_BASE_WEIGHTS:-true}"
  --keep_eval_checkpoints false --async_eval_ngpus -1
  --keep_checkpoint_every "${K2H_KEEP_CKPT_EVERY:--1}"
  --disable_workers_print "${DISABLE_WORKERS_PRINT:-true}" --log_wandb "${K2H_LOG_WANDB}"
  ${WANDB_ARGS}
  --dump_dir "${K2H_SAVE_DIR}"
)
# K2H_RECTIFIER_TYPE (optional): vanilla or gated adds the BBQ draft rectifier (W2 split over the
# vocabulary across TP, W1 replicated with a TP gradient sum), rank K2H_RECTIFIER_RANK (default 256).
# Unset = no rectifier, the arguments are unchanged.
if [[ -n "${K2H_RECTIFIER_TYPE:-}" ]]; then
  command+=(--model.rectifier_type "${K2H_RECTIFIER_TYPE}"
    --model.rectifier_rank "${K2H_RECTIFIER_RANK:-256}" --model.rectifier_seed 42)
fi
# K2H_LORA_SKIP_LAYER_IDS (optional): layers that get no LoRA at all and stay frozen base layers,
# e.g. "1,3,5" or "10-20" (0-based, ranges inclusive). Empty = LoRA on every layer, as before.
if [[ -n "${K2H_LORA_SKIP_LAYER_IDS:-}" ]]; then
  command+=(--model.lora_skip_layer_ids "${K2H_LORA_SKIP_LAYER_IDS}")
fi
# LORA_TIE_DIRECT_ROUTED=true (optional): the direct expert of each MoE layer reuses the routed
# experts' shared adapter, i.e. one adapter for all FFN experts of a layer. Needs
# LORA_EXPERT_MODE=shared and LORA_TARGETS with experts and fc1/fc2/fc3.
if [[ "${LORA_TIE_DIRECT_ROUTED:-false}" == true ]]; then
  command+=(--model.lora_tie_direct_routed true)
fi
if [[ -n "${K2H_RUN_UNTIL_STEP}" ]]; then
  command+=(--run_until_step "${K2H_RUN_UNTIL_STEP}")
fi
if [[ -n "${K2H_CHECKPOINT_STEPS}" ]]; then
  command+=(--checkpoint_steps "${K2H_CHECKPOINT_STEPS}")
fi
# Size threshold for LORA_FSDP_NEST_FROZEN=true units (config default 1<<19).
if [[ -n "${LORA_FSDP_NEST_FROZEN_MIN_NUMEL:-}" ]]; then
  command+=(--model.lora_fsdp_nest_frozen_min_numel "${LORA_FSDP_NEST_FROZEN_MIN_NUMEL}")
fi

if [[ "${K2H_DRY_RUN}" == 1 ]]; then
  printf 'nodes=%s world=%s dp=%s mb=%s ga=%s gbs=%s rows_per_rank=%s\n' \
  "${NODES}" "${WORLD}" "${DP}" "${MB}" "${GA}" "${GBS}" "$((MB*GA))"
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

: "${SLURM_JOB_ID:?Submit with sbatch}"
test -f "${DUO3_ROOT}/trainers/k2h375b/train_k2h375b_xllm_lora_sharded_multispan.py"
test -f "${K2H_BASE_MODEL_DIR}/READY"
test -d "${K2H_TOKENIZER_DIR}"
test -d "${K2H_DATA_DIR}"
base_tp="$("${MOVA_PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_parallel_size"])' "${K2H_BASE_MODEL_DIR}/config.json")"
if [[ "${base_tp}" != "${TP}" ]]; then
  echo "Base ${K2H_BASE_MODEL_DIR} was converted for TP=${base_tp}, run uses K2H_TP=${TP}" >&2
  exit 2
fi
shopt -s nullglob
arrow_shards=("${K2H_DATA_DIR}"/*.arrow)
if (( ${#arrow_shards[@]} == 0 )); then
  echo "No Arrow shards found in ${K2H_DATA_DIR}" >&2
  exit 2
fi
if [[ "${K2H_RESUME}" == false && -e "${K2H_SAVE_DIR}/config.json" ]]; then
  echo "Refusing to overwrite an existing training run: ${K2H_SAVE_DIR}" >&2
  exit 2
fi
cd "${DUO3_ROOT}"
"${MOVA_PYTHON}" -c 'from xllm.data.iterator.mova_arrow import MoVAArrowIterator; from xllm.modules.multihead_attention import HybridFlashFlexMask'
mkdir -p "${K2H_SAVE_DIR}"

srun -u --nodes="${NODES}" --ntasks="${WORLD}" --ntasks-per-node=8 \
  --gpus-per-node=8 --cpus-per-task=16 --cpu-bind=cores --gpu-bind=none \
  --exact --exclusive --mem=0 --kill-on-bad-exit=1 bash -c '
    cache_root="${TMPDIR:-/tmp}/k2h375b-${SLURM_JOB_ID}/rank-${SLURM_PROCID}"
    # MOVA_COMPILE_CACHE_DIR (opt-in): a persistent per-rank inductor/triton cache
    # (<dir>/rank-N) that survives restarts. The default /tmp/mova-<job>/rank-N is
    # new every job, so after each restart every rank recompiles flex-attention
    # and a compiling rank stalls every other rank at the next collective, so the
    # first minutes after a restart run very slow steps. Per rank, not one
    # shared dir: triton writes cache entries non-atomically and concurrent ranks
    # read half-written files from one another (FileNotFoundError on
    # triton_tem_*.source). Keep this comment free of quotes:
    # it sits inside the single-quoted bash -c script.
    if [[ -n "${MOVA_COMPILE_CACHE_DIR:-}" ]]; then
      cache_root="${MOVA_COMPILE_CACHE_DIR}/rank-${SLURM_PROCID}"
    fi
    export TORCHINDUCTOR_CACHE_DIR="${cache_root}/inductor"
    export TRITON_CACHE_DIR="${cache_root}/triton"
    export PYTORCH_KERNEL_CACHE_PATH="${cache_root}/kernel"
    export TORCH_EXTENSIONS_DIR="${cache_root}/extensions"
    mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" \
      "${PYTORCH_KERNEL_CACHE_PATH}" "${TORCH_EXTENSIONS_DIR}"
    exec "$@"
  ' bash "${command[@]}"
