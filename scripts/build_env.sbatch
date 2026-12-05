#!/usr/bin/env bash
# Build the xLLM runtime for MoVA block-diffusion LoRA training.
#
# Idempotent: re-running skips any stage that already succeeded, so this can be
# resubmitted after a partial failure without redoing the big compiles.
#
# Toolchain notes (all verified on this cluster):
#   * NVIDIA's own nvidia-cuda-nvcc-cu12 wheel ships ONLY ptxas -- no nvcc,
#     cudafe++ or cicc -- so it cannot compile extensions. nvcc 12.8.93 comes
#     from conda-forge instead.
#   * torch 2.9+cu128 hard-fails on nvcc 13.x (major-version check), so the
#     GPU node's system CUDA 13.2 is deliberately NOT used.
#   * conda's CUDA layout splits headers/libs under targets/<arch>/, so a shim
#     prefix with bin/include/lib64 symlinks is what CUDA_HOME must point at.
#   * The login/compute images ship gcc without a C++ frontend (no cc1plus),
#     so a conda-forge gxx must be first on PATH for nvcc to work.

# Usage (from the repo root; pass site account/QoS on the command line if they differ):
#   sbatch scripts/build_env.sbatch
# Compiling needs no GPU, so this runs on a CPU node; the doctor's flash-attn
# kernel checks are skipped there. Run `bash scripts/env.sh --doctor` on a
# GPU node afterwards to check them.
# Override MOVA_HOME / MOVA_ENV_DIR / ... (see scripts/env.sh) to build somewhere else.
#SBATCH --job-name=mova-env-build
#SBATCH --partition=cpuonly
#SBATCH --account=arch
#SBATCH --qos=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --signal=SIGTERM@60
#SBATCH --output=mova-env-build-%j.out
#SBATCH --error=mova-env-build-%j.err

set -uo pipefail

# sbatch copies the script to a spool dir, so locate the repo from the submit dir.
REPO="${MOVA_SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/scripts/env.sh" ]] || { echo "run from the repo root (or set MOVA_SRC)"; exit 2; }

say()  { echo "[$(date -u +%H:%M:%S)] $*"; }
result(){ echo "RESULT[$1] $2"; }

# Canonical toolchain wiring. Safe to source even though stages below create
# the conda prefixes: scripts/env.sh only exports paths, it does not require them yet.
export MOVA_SRC="$REPO"
source "$REPO/scripts/env.sh"
SRC="$MOVA_SRC"; ENV_DIR="$MOVA_ENV_DIR"; CUDA_PREFIX="$MOVA_CUDA_PREFIX"
TOOLCHAIN="$MOVA_TOOLCHAIN"; CUDA_HOME="$MOVA_CUDA_HOME"
STAMP="${MOVA_BUILD_LOGS:-$MOVA_HOME/logs/mova-env-build}"
mkdir -p "$STAMP"

say "host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -2

########################################################################
say "=== stage 1: CUDA toolchain (nvcc 12.8) + host g++ ==="
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  if [[ ! -x "$CUDA_PREFIX/bin/nvcc" ]]; then
    conda create -y -p "$CUDA_PREFIX" --override-channels -c conda-forge \
      "cuda-nvcc=12.8.93" "cuda-cudart-dev=12.8.*" 2>&1 | tail -3
  fi
  rm -rf "$CUDA_HOME"; mkdir -p "$CUDA_HOME"
  ln -sf "$CUDA_PREFIX/bin"                        "$CUDA_HOME/bin"
  ln -sf "$CUDA_PREFIX/nvvm"                       "$CUDA_HOME/nvvm"
  ln -sf "$CUDA_PREFIX/targets/x86_64-linux/include" "$CUDA_HOME/include"
  ln -sf "$CUDA_PREFIX/targets/x86_64-linux/lib"     "$CUDA_HOME/lib64"
  ln -sf "$CUDA_PREFIX/targets/x86_64-linux/lib"     "$CUDA_HOME/lib"
fi
if [[ ! -x "$TOOLCHAIN/bin/g++" ]]; then
  conda create -y -p "$TOOLCHAIN" --override-channels -c conda-forge "gxx=13" 2>&1 | tail -3
fi

# PATH/CUDA_HOME wiring lives in scripts/env.sh. The header repair links torch's
# bundled headers, so it is a no-op until stage 2 has installed torch.
mova_repair_cuda_headers
say "nvcc: $(nvcc --version | tail -1)"
say "g++:  $(g++ --version | head -1)"
result stage1 "nvcc+toolchain ready"

########################################################################
say "=== stage 2: venv + torch 2.9.0 (cu128) ==="
command -v uv >/dev/null || pip install -q uv
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  uv venv --python 3.12 "$ENV_DIR" || { result stage2 FAIL; exit 1; }
fi
PY="$ENV_DIR/bin/python"
VP="uv pip install --python $PY"
$VP -q ninja packaging einops 2>&1 | tail -2
if ! $PY -c 'import torch' 2>/dev/null; then
  $VP -q torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 triton==3.5.0 2>&1 | tail -5
fi
result stage2 "$("$PY" -c 'import torch;print(torch.__version__, torch.version.cuda)' 2>&1|tail -1)"
# The header repair needs torch's bundled nvidia/*/include, so it has to run
# again now that torch is installed (the stage-1 call is a no-op on a fresh venv).
mova_repair_cuda_headers
for h in cusparse.h curand.h cusolverDn.h cufft.h nvtx3/nvToolsExt.h cublasLt.h cublas_v2.h; do
  [[ -e "$CUDA_HOME/include/$h" ]] || { say "  missing header after repair: $h"; result stage2 FAIL; exit 1; }
done

########################################################################
say "=== stage 3: python deps ==="
# flash-attn is pinned in requirements.txt but only builds with
# --no-build-isolation (it needs torch at build time). Installing it inside the
# bulk transaction aborts EVERYTHING when it fails, so it is filtered out here
# and installed separately in stage 4.
REQ="$STAMP/requirements-no-flashattn.txt"
grep -vi '^flash[-_]attn' "$SRC/requirements.txt" > "$REQ"
$VP -q -r "$REQ" 2>&1 | tail -6
$VP -q pytest pyarrow numpy 2>&1 | tail -2
result stage3 "typeguard=$($PY -c 'import importlib.metadata as m;print(m.version("typeguard"))' 2>&1|tail -1)"

########################################################################
say "=== stage 4: flash-attn 2.8.3 (long compile) ==="
if ! $PY -c 'import flash_attn' 2>/dev/null; then
  # Builds the FA2 CUDA kernels from source unless a matching prebuilt wheel
  # exists (none for torch 2.9). FA3 is a separate, optional package.
  $VP flash-attn==2.8.3 --no-build-isolation 2>&1 | tail -12
fi
result stage4 "$("$PY" -c 'import flash_attn;print("flash_attn",flash_attn.__version__)' 2>&1|tail -1)"

########################################################################
say "=== stage 5: build xllm_extension (bundled TransformerEngine) ==="
cd "$SRC" || exit 1
# editable_mode=compat keeps imports resolving to this source tree.
# Full output goes to a file: nvcc errors are buried deep and `tail` hides them.
BUILD_LOG="$STAMP/xllm_extension_build.log"
if $VP -e . --no-build-isolation --config-settings editable_mode=compat \
      > "$BUILD_LOG" 2>&1; then
  say "  build succeeded (full log: $BUILD_LOG)"
else
  say "  BUILD FAILED -- first errors:"
  grep -m 25 -E "error:|Error|fatal error" "$BUILD_LOG" | head -25
fi
# import torch first: the extension links libc10, which torch loads
result stage5 "$("$PY" -c 'import torch,xllm_extension,xllm_extension.ops;print("xllm_extension OK")' 2>&1|tail -1)"

########################################################################
say "=== stage 6: trainers import cleanly ==="
cd "$SRC" || exit 1
nbad=0
for mod in trainers.mova.train_mova_xllm_lora_sharded trainers.mova.train_mova_xllm_lora_sharded_multispan \
           trainers.dense.train_bbq_xllm_lora_sharded trainers.dense.train_bbq_xllm_lora_sharded_multispan; do
  if $PY -c "import $mod" 2>"$STAMP/imp-$mod.err"; then
    say "  import OK   $mod"
  else
    say "  import FAIL $mod"; tail -8 "$STAMP/imp-$mod.err"; nbad=$((nbad+1))
  fi
done
result stage6 "import_failures=$nbad"

########################################################################
say "=== stage 7: full CPU unit test suite ==="
cd "$SRC" || exit 1
PYTHONPATH="$SRC:$SRC/tests" CUDA_VISIBLE_DEVICES= $PY -m pytest -q -p no:cacheprovider tests/ \
  > "$STAMP/pytest.log" 2>&1
grep -E "^(FAILED|ERROR)" "$STAMP/pytest.log" | head -25
result stage7 "$(tail -1 "$STAMP/pytest.log")"

########################################################################
say "=== stage 8: tiny random-init MoVA GPU training step ==="
# Optional: the tiny-model smoke script lives outside the repo.
SMOKE="${MOVA_GPU_SMOKE:-$MOVA_HOME/mova_build/smoke_mova_gpu.py}"
if [[ -f "$SMOKE" ]]; then
  $PY "$SMOKE" 2>&1 | tail -40
  result stage8 "see-log-above"
else
  result stage8 "skipped (no $SMOKE)"
fi

say "=== doctor ==="
if mova_doctor; then result doctor "env OK"; else result doctor "FAIL (see above)"; fi

say "=== BUILD COMPLETE ==="