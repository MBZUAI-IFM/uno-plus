#!/usr/bin/env bash
# Single source of truth for the MoVA/xLLM runtime environment.
#
#   source <repo>/scripts/env.sh      (e.g. after cloning main)
#
# Every location below can be overridden by exporting it before sourcing
# (MOVA_HOME, MOVA_ENV_DIR, MOVA_CUDA_PREFIX, MOVA_TOOLCHAIN, MOVA_CUDA_HOME,
# MOVA_SRC). MOVA_SRC defaults to the repo this file lives in.
#
# Every sbatch script should source this instead of hand-rolling exports. The
# layout it describes is a three-way hybrid and the pieces are NOT on sys.path:
#
#   envs/xllm-mova   uv-created venv; holds ALL Python packages incl. torch
#   envs/cuda128     conda prefix supplying nvcc 12.8.93 + CUDA headers
#   envs/toolchain   conda prefix supplying g++ 13.4 (the cluster image has gcc
#                    but no C++ frontend, so cc1plus is missing)
#   envs/cuda128-home  hand-made CUDA_HOME shim of symlinks into cuda128,
#                    because conda splits headers/libs under targets/<arch>/
#                    while torch insists on CUDA_HOME/{bin,include,lib64}
#
# Run `bash scripts/env.sh --doctor` to verify the whole chain resolves.
#
# Safe to source under `set -euo pipefail`: touches no unset variable and
# defines no traps.

# --------------------------------------------------------------------------
# Canonical locations
# --------------------------------------------------------------------------
: "${MOVA_HOME:=$HOME}"
export MOVA_HOME

: "${MOVA_ENV_DIR:=$MOVA_HOME/envs/xllm-mova}"        # the uv venv
: "${MOVA_CUDA_PREFIX:=$MOVA_HOME/envs/cuda128}"      # conda: nvcc + headers
: "${MOVA_TOOLCHAIN:=$MOVA_HOME/envs/toolchain}"      # conda: g++
: "${MOVA_CUDA_HOME:=$MOVA_HOME/envs/cuda128-home}"   # CUDA_HOME shim
# repo (editable xllm): the checkout containing this file
: "${MOVA_SRC:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export MOVA_ENV_DIR MOVA_CUDA_PREFIX MOVA_TOOLCHAIN MOVA_CUDA_HOME MOVA_SRC

# Interpreter and tools.
export PY="$MOVA_ENV_DIR/bin/python"
export NVCC="$MOVA_CUDA_HOME/bin/nvcc"

# --------------------------------------------------------------------------
# Toolchain wiring
#
# PATH order matters and is not cosmetic:
#   1. venv/bin      -> ninja, and the interpreter that torch/flash_attn expect
#   2. toolchain/bin -> g++/cc1plus, which nvcc invokes as the host compiler
#   3. cuda128-home/bin -> nvcc itself
# Losing (2) yields the misleading "gcc: cannot execute 'cc1plus'".
# Losing (3) makes torch fall back to the node's CUDA 13.2, which torch's
# cu128 build rejects on a major-version check.
# --------------------------------------------------------------------------
case ":$PATH:" in
  *":$MOVA_ENV_DIR/bin:"*) ;;
  *) export PATH="$MOVA_ENV_DIR/bin:$PATH" ;;
esac
case ":$PATH:" in
  *":$MOVA_TOOLCHAIN/bin:"*) ;;
  *) export PATH="$MOVA_TOOLCHAIN/bin:$PATH" ;;
esac
case ":$PATH:" in
  *":$MOVA_CUDA_HOME/bin:"*) ;;
  *) export PATH="$MOVA_CUDA_HOME/bin:$PATH" ;;
esac

export CUDA_HOME="$MOVA_CUDA_HOME"
export LD_LIBRARY_PATH="$MOVA_CUDA_PREFIX/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"   # H200 = sm90

# Repo on PYTHONPATH so the top-level trainer modules import by name.
# ${PYTHONPATH:-} matters: under `set -u` a bare $PYTHONPATH aborts the shell.
case ":${PYTHONPATH:-}:" in
  *":$MOVA_SRC:"*) ;;
  *) export PYTHONPATH="$MOVA_SRC${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

# Runtime knobs shared by the smoke tests and the real launcher.
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=32
# Bound nvcc fan-out; the TE and FA3 builds will otherwise exhaust host RAM.
export MAX_JOBS="${MAX_JOBS:-8}"

# --------------------------------------------------------------------------
# Optional: repair the CUDA include shim.
#
# conda's libcusparse-dev / libcusolver-dev / libcurand-dev / libcufft-dev all
# require cuda-version 13.4 and so cannot coexist with our 12.8 nvcc. torch
# already ships cu128-matched headers for every one of them under
# site-packages/nvidia/*/include, and PyTorch's own ATen headers need
# cusparse.h, so link those into the CUDA prefix instead. Idempotent: never
# clobbers a header conda already provides.
# --------------------------------------------------------------------------
mova_repair_cuda_headers() {
  local nvinc="$MOVA_ENV_DIR/lib/python3.12/site-packages/nvidia"
  local tgt="$MOVA_CUDA_PREFIX/targets/x86_64-linux/include"
  [ -d "$nvinc" ] || return 0
  [ -d "$tgt" ] || return 0
  local n=0 d e b
  for d in "$nvinc"/*/include; do
    [ -d "$d" ] || continue
    for e in "$d"/*; do
      b=$(basename "$e")
      [ -e "$tgt/$b" ] && continue
      ln -sfn "$e" "$tgt/$b" && n=$((n+1))
    done
  done
  [ "$n" -gt 0 ] && echo "scripts/env.sh: linked $n torch-bundled CUDA headers" >&2
  return 0
}

# --------------------------------------------------------------------------
# Optional: select the flash-attention backend.
#
# xllm/modules/fused_ops/attention/flash.py hard-imports flash_attn_3._C
# whenever ENABLE_FLASH_ATTENTION_3 is true, so pointing that at an absent
# (Hopper-only, separately built) package aborts the run at import time.
# Probe with the same interpreter that will train, and only select FA3 when its
# kernels genuinely register. Set MOVA_SKIP_FA3_PROBE=1 to leave it alone and
# let examples/mova-36b/train.sh do its own probe.
# --------------------------------------------------------------------------
# The FA3 probe, as a single `python -c` program so it can be dropped into an
# `if` or the doctor's _chk with no scratch file. Kept in one function because
# the probe and the doctor must never drift apart. Kept quote-free (double
# quotes only) so the shell can wrap it in '...' unchanged.
#
# Three measured facts on the H200 node (see the comments at each step) shape it:
#   1. flash_attn_3/__init__.py only reads the dist version. The kernels live in
#      the _C extension, so `import flash_attn_3` never even loads the .so and
#      leaves the namespace empty -- that is why the old probe reported FA3
#      missing on a correctly installed box.
#   2. `for n in torch.ops.flash_attn_3` is NOT a registry dump: _OpNamespace
#      __iter__ returns a cache of names already looked up on that namespace
#      object, so it under-reports. It printed [] while fwd was registered, and
#      then grew by one element for every hasattr() done before it.
#   3. xllm's FA3 path needs exactly two ops, fwd and bwd. Its "varlen" helpers
#      (_flash_attention_varlen_fwd/_bwd) also call fwd/bwd, passing cu_seqlens;
#      varlen_fwd/varlen_bwd are only ever reached on the FA2 branch, out of the
#      flash_attn_2_cuda namespace. So requiring varlen here would reject a
#      working install. hasattr() on the namespace is a real dispatcher lookup
#      (it goes through torch._C._jit_get_operation), which is what we need.
mova_fa3_probe_py() {
  echo 'import torch, flash_attn_3._C;from flash_attn_3 import flash_attn_interface;ns=torch.ops.flash_attn_3;have=[n for n in ("fwd","varlen_fwd","bwd","varlen_bwd","fwd_combine","get_scheduler_metadata","_flash_attn_forward","_flash_attn_backward") if hasattr(ns,n)];want=["fwd","bwd"];assert all(n in have for n in want),"flash-attn 3 needs ops %s but registered %s"%(want,have);print("flash-attn 3 ops:"," ".join(have))'
}
mova_probe_flash_attn() {
  [ "${MOVA_SKIP_FA3_PROBE:-0}" = "1" ] && return 0
  # torch MUST be imported first: flash_attn_3._C links against libc10, which
  # only torch puts on the loader path. Importing FA3 first fails even when the
  # package is installed correctly.
  # The _C import is the load-bearing part: it is what dlopens the kernels and
  # registers fwd/bwd. The interface import on top of it registers the two
  # python-level custom_ops and proves that half of the install is intact too.
  # The final assert is what discriminates: the op names xllm will call must
  # actually be resolvable in the namespace.
  if "$PY" -c "$(mova_fa3_probe_py)" >/dev/null 2>&1; then
    export ENABLE_FLASH_ATTENTION_3=TRUE
    echo "scripts/env.sh: flash-attn 3 available, ENABLE_FLASH_ATTENTION_3=TRUE" >&2
  else
    unset ENABLE_FLASH_ATTENTION_3
    echo "scripts/env.sh: flash-attn 3 unavailable, using flash-attn 2 kernels" >&2
  fi
  return 0
}

# --------------------------------------------------------------------------
# Doctor
# --------------------------------------------------------------------------
mova_doctor() {
  local fail=0 on_gpu=0
  # The flash-attn extensions dlopen CUDA, so their import needs a real driver.
  # On a CPU-only node that is an environment fact, not a broken install.
  if "$PY" -c 'import torch;raise SystemExit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
    on_gpu=1
  fi
  _chk() { if eval "$2" >/dev/null 2>&1; then printf '  %-34s OK\n' "$1"; else printf '  %-34s FAIL\n' "$1"; fail=1; fi; }
  _skip() { printf '  %-34s SKIP (needs a GPU node)\n' "$1"; }
  printf 'MoVA/xLLM environment doctor%s\n' "$([ "$on_gpu" -eq 1 ] && echo " [GPU visible]" || echo " [no GPU: CPU-only node]")"
  printf '  %-34s %s\n' "venv" "$MOVA_ENV_DIR"
  printf '  %-34s %s\n' "repo (PYTHONPATH)" "$MOVA_SRC"
  printf '  %-34s %s\n' "CUDA_HOME" "$CUDA_HOME"
  _chk "python" "[ -x '$PY' ]"
  _chk "nvcc 12.8 (not node CUDA 13.x)" "'$NVCC' --version | grep -q 'release 12.8'"
  _chk "g++ + cc1plus" "'$MOVA_TOOLCHAIN/bin/g++' --version"
  _chk "cc1plus binary" "ls '$MOVA_TOOLCHAIN'/libexec/gcc/*/*/cc1plus"
  _chk "ninja on PATH" "command -v ninja"
  _chk "torch cu128" "'$PY' -c 'import torch;assert torch.version.cuda==\"12.8\"'"
  _chk "xllm_extension" "'$PY' -c 'import torch, xllm_extension, xllm_extension.ops'"
  _chk "xllm package" "'$PY' -c 'import xllm'"
  _chk "mova trainer importable" "'$PY' -c 'import trainers.mova.train_mova_xllm_lora_sharded_multispan'"
  _chk "cusparse.h in CUDA_HOME" "[ -e '$CUDA_HOME/include/cusparse.h' ]"
  _chk "nvtx3 header in CUDA_HOME" "[ -e '$CUDA_HOME/include/nvtx3/nvToolsExt.h' ]"
  if [ "$on_gpu" -eq 1 ]; then
    # torch first for both: both extensions link libc10, which only torch puts
    # on the loader path. Importing either first fails even when installed.
    _chk "flash-attn 2 kernels" "'$PY' -c 'import torch, flash_attn_2_cuda'"
    # Run the FA3 probe once and report both the verdict and the op list from
    # that single run: _chk swallows stdout, and re-running would dlopen the
    # ~1 GB _C .so a second time.
    if fa3_out=$("$PY" -c "$(mova_fa3_probe_py)" 2>&1); then
      printf '  %-34s OK\n' "flash-attn 3 kernels"
      printf '  %-34s %s\n' "flash-attn 3 ops" "$fa3_out"
    elif printf '%s\n' "$fa3_out" | grep -q "No module named 'flash_attn_3'" \
         && [ -z "${ENABLE_FLASH_ATTENTION_3:-}" ]; then
      # FA3 is optional (the README install does not build it); FA2 is used.
      printf '  %-34s %s\n' "flash-attn 3 kernels" "not installed (optional; FA2 is used)"
    else
      printf '  %-34s FAIL\n' "flash-attn 3 kernels"
      printf '  %-34s %s\n' "flash-attn 3 ops" "$(printf '%s\n' "$fa3_out" | tail -1)"
      fail=1
    fi
  else
    _skip "flash-attn 2 kernels"; _skip "flash-attn 3 kernels"
  fi
  printf '  %-34s %s\n' "ENABLE_FLASH_ATTENTION_3" "${ENABLE_FLASH_ATTENTION_3:-<unset: FA2>}"
  printf '  %-34s %s\n' "TORCH_CUDA_ARCH_LIST" "$TORCH_CUDA_ARCH_LIST"
  if [ "$fail" -eq 0 ]; then printf 'RESULT: env OK\n'; else printf 'RESULT: env INCOMPLETE (see FAIL above)\n'; fi
  return "$fail"
}

# Executed rather than sourced: run the doctor.
if [ "${BASH_SOURCE[0]:-$0}" = "${0}" ]; then
  mova_doctor
fi