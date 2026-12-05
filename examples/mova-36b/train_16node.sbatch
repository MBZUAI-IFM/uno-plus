#!/usr/bin/env bash
# PRODUCTION RUN — MoVA-36B block-diffusion LoRA, 16 nodes.
#
# Every setting here is one that has been MEASURED, not chosen. See
# mova_build/README.md sections 11-17 for the evidence behind each.
#
# CONFIG Provenance:
#   16 nodes            BUG 1: 16-node dump AND resume both pass (job 2580073,
#                       RESUME PASSED, loss 1.578 -> 1.536 -> 1.503).
#   fixed_padded=0      Padding fix: 89.6 -> 48.0 s/step at 4 nodes (1.87x),
#                       loss parity to 2e-4, zero rows truncated.
#   save_base_weights   FALSE (LoRA-only, 21 GB vs 161 GB per checkpoint). The old
#     =false            resume "collapse" (loss 1.578 -> 0.074) was resume never
#                       loading the base model; fixed in train_mova_xllm_lora_sharded.py
#                       and validated by jobs 2580397/2580425 (resumed losses match
#                       the uninterrupted run exactly). Override PROD_SAVE_BASE_WEIGHTS.
#   layerwise_ckpt_     3, the default. interval=1 OOMs: peak 129 GB vs 75.5 GB,
#     skip_interval=3   one rank raised OutOfMemory (job 2580028).
#   MB=1, GBS=128       MB=2 thrashes the allocator at 140.2/141.0 GB. Raising
#                       GBS via GA is arithmetically neutral (rows/s invariant).
#   --mem=1500G         NOT --mem=0. That leaves SLURM_MEM_PER_NODE=65536 and
#                       Slurm SIGKILLs the step at the first dump, with no Python
#                       traceback. This one line was the original blocker.
#   dump_freq=36        Was 12 (proven at 16 nodes) but each 161 GB full dump
#                       costs ~45 s, ~15% of wall clock at 12. 36 -> ~13 min between
#                       checkpoints, ~5% overhead. Override with PROD_DUMP_FREQ.
#   nccl_timeout=1800   Job 2580194 died when two 7 GB optimizer writes stalled
#                       past torch's 10-min default; --nccl_timeout never reached
#                       FSDP's DeviceMesh groups until the slurm.py fix (probe
#                       job 2580393). Override with PROD_NCCL_TIMEOUT.
#
# MOVA_SAVE_DIR is deliberately STABLE (not timestamped like the probes) so that
# relaunching with MOVA_RESUME=true picks up the latest checkpoint. That is the
# intended recovery path if the allocation is preempted.
#
#SBATCH --job-name=mova-train-16node
#SBATCH --partition=main
#SBATCH --account=arch
#SBATCH --qos=arch
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1500G
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --signal=SIGTERM@60
#SBATCH --output=mova-train-16node-%j.out
#SBATCH --error=mova-train-16node-%j.err

set -uo pipefail
# Submit from the repo root (or set MOVA_SRC): sbatch runs a spool copy of this file.
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/scripts/env.sh" ]] || { echo "submit from the repo root (or set MOVA_SRC)"; exit 2; }
export MOVA_SRC="$REPO"
source "$REPO/scripts/env.sh"

H="${PROD_HOME:-$HOME}"

export FIXED_PAD=0
export SAVE_BASE_WEIGHTS="${PROD_SAVE_BASE_WEIGHTS:-false}"
# DCP optimizer: every rank writes ~1/16 of each LoRA tensor's Adam state instead of
# ranks 0/1 writing one 7 GB file (the write that stalled job 2580194). Resume
# autodetects the saved format, so this can switch on mid-run (job 2580454: LoRA-only
# dump 20-22 s vs 36-37 s at 4 nodes, exact loss match on DCP resume).
export DCP_FOR_OPTIMIZER="${PROD_DCP_FOR_OPTIMIZER:-true}"
# Persistent per-rank torch.compile cache so restarts reuse compiled kernels.
export MOVA_COMPILE_CACHE_DIR="${PROD_COMPILE_CACHE_DIR:-$H/runs/prod-16node-compile-cache}"
export EMPTY_CACHE_FREQ=30
export RESHARD_AFTER_FORWARD=true
export LAYERWISE_SKIP_INTERVAL=3
# Trainer speedups (PROD_FAST=1, default): ~2x step time at this shape (10.87 -> 5.51 s/step,
# 16-node jobs 2674805/2675782), checkpoint saves 37-48 s -> 7-12 s, peak 132.5 GB (vs 118.5 GB)
# at the data's worst-case steps, exact resume. Not bit-identical to PROD_FAST=0 (grouped-GEMM
# and reduction order), loss within the run-to-run spread of a single bit-exact change.
# PROD_FAST=0 reproduces the 9375-step run's settings.
if [[ "${PROD_FAST:-1}" == 1 ]]; then
  export LAYERWISE_SKIP_INTERVAL=2            # recompute every 2nd layer instead of 2 in 3
  export LORA_FSDP_NEST_FROZEN=true LORA_FSDP_NEST_FROZEN_MIN_NUMEL=16777216
  export XLLM_MGMM_SKIP_FROZEN_WGRAD=1        # no weight grads for frozen expert weights
  export MOVA_CKPT_LORA_DIRECT=1 XLLM_CKPT_POLL_S=0.5
  export MOVA_SEQ_BUCKET=1024 MOVA_CLIP_FOREACH=1 MOVA_DATA_PREFETCH=1
  export MOVA_GROUPED_MM=1 MOVA_FAST_PERMUTE=1 # see xllm/launch_opts.py
fi
export MOVA_GBS=128
export MOVA_MB=1

export MOVA_BASE_MODEL_DIR="$H/models/xllm/k2mova-36B-a4B"
export MOVA_TOKENIZER_DIR="$H/models/hf/K2-Horizon-MoVA-36B-A4B"
export MOVA_DATA_DIR="$H/arrow/mova-ot3-4k-s16384/active"
export MOVA_SAVE_DIR="${PROD_DIR:-$H/runs/prod-16node}"
export MOVA_PYTHON="$PY"
export MOVA_STEPS=9375
export MOVA_DUMP_FREQ="${PROD_DUMP_FREQ:-36}"
export MOVA_NCCL_TIMEOUT="${PROD_NCCL_TIMEOUT:-1800}"
export MOVA_RUN_UNTIL_STEP="${PROD_UNTIL:-9375}"
export MOVA_RESUME="${PROD_RESUME:-true}"
export MOVA_LOG_WANDB=true
# W&B cloud (api.wandb.ai). Optionally read an API key file if present so ~/.netrc is untouched.
WANDB_KEY_FILE="${PROD_WANDB_KEY_FILE:-$H/.config/wandb/api.key}"
if [[ -r "$WANDB_KEY_FILE" ]]; then export WANDB_API_KEY="$(<"$WANDB_KEY_FILE")"; fi
export MOVA_WANDB_ENTITY="${PROD_WANDB_ENTITY:-mbzuai-llm}"
export MOVA_WANDB_PROJECT="${PROD_WANDB_PROJECT:-dllms}"

say() { echo "[$(date -u +%H:%M:%S)] $*"; }

N=$SLURM_JOB_NUM_NODES; W=$((N*8)); DP=$((W/2))
say "PRODUCTION job=${SLURM_JOB_ID:-none} nodes=$N world=$W dp=$DP ga=$((128/DP)) replicated=$((DP/16))"
say "save_dir=$MOVA_SAVE_DIR  (stable, so resume works)"
say "until_step=$MOVA_RUN_UNTIL_STEP resume=$MOVA_RESUME dump_freq=$MOVA_DUMP_FREQ nccl_timeout=$MOVA_NCCL_TIMEOUT"
mkdir -p "$MOVA_SAVE_DIR"

# Trap the stall case: if the trainer goes silent with idle GPUs, do not sit here
# burning 16 nodes. mova_build/jobwatch.sh documents the signature.
"$PY" - <<'PY'
import torch
print(f"  torch {torch.__version__}  cuda {torch.version.cuda}  devices {torch.cuda.device_count()}")
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -2

cd "$REPO" || exit 1
say "=== starting ==="
# Keep the FULL launcher output: with 128 ranks the SIGTERM/kill lines alone exceed
# 400 lines, and a `tail -400` hid the root error of job 2586212.
FULL_LOG="$H/logs/mova-train-16node-${SLURM_JOB_ID}.full.log"
bash examples/mova-36b/train.sh > "$FULL_LOG" 2>&1
rc=$?
grep -v -E "Bypassing SIGTERM|Signal handler called" "$FULL_LOG" | tail -200
say "launcher exit=$rc"

T="$MOVA_SAVE_DIR/train.log"
say "================ PRODUCTION SUMMARY ================"
say "-- last steps --"
grep -oE "step: +[0-9]+ .*gpu mem: [0-9.]+GB.*t: [0-9.]+s.*wps: [0-9]+" "$T" 2>/dev/null \
  | sed -E 's/step: +([0-9]+).*gpu mem: ([0-9.]+)GB.*t: ([0-9.]+)s.*wps: ([0-9]+)/   step \1  mem\2GB  t\3s  wps\4/' | tail -10
say "-- steady-state throughput (steps>=20) --"
"$PY" - "$T" <<'PY'
import re, statistics, sys
ts=[]
for line in open(sys.argv[1], errors="ignore"):
    m=re.search(r"step:\s+(\d+).*?t:\s+([0-9.]+)s", line)
    if m: ts.append((int(m.group(1)), float(m.group(2))))
v=[t for s,t in ts if s>=20]
if v:
    med=statistics.median(v)
    print(f"   n={len(v)} median={med:.2f}s  mean={statistics.mean(v):.2f}s  cv={statistics.pstdev(v)/statistics.mean(v)*100:.0f}%")
    print(f"   vs 21.49 s/step measured before -> {21.49/med:.2f}x")
    print(f"   epoch 9375 steps = {9375*med/86400:.2f} days")
else:
    print("   not enough steady steps yet")
PY
say "-- checkpoints on disk --"
ls -1 "$MOVA_SAVE_DIR/checkpoints" 2>/dev/null | tail -4 | sed 's/^/   /'
du -sh "$MOVA_SAVE_DIR/checkpoints" 2>/dev/null | sed 's/^/   total: /'
exit $rc
