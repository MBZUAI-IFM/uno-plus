#!/usr/bin/env bash
# Submit Ben's unchanged MoVA Arrow job with the selected router-KL settings.
# Set the same MOVA_BASE_MODEL_DIR, MOVA_TOKENIZER_DIR, MOVA_DATA_DIR, and
# MOVA_SAVE_DIR as for examples/mova-36b/train.sh. Pass Slurm options to this script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# sbatch runs a spool copy of the launcher, which cannot find the checkout
# from its own path; pass it explicitly (sbatch exports the environment).
export DUO3_ROOT="${DUO3_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
export MOVA_ROUTER_KL_WEIGHT="${MOVA_ROUTER_KL_WEIGHT:-8.259085583502024}"
export MOVA_ROUTER_KL_TEMPERATURE="${MOVA_ROUTER_KL_TEMPERATURE:-1.0}"

# MOVA_DRY_RUN=1 prints the submission instead of making it, so the script can
# be inspected without putting a 16-node job in the queue.
if [[ "${MOVA_DRY_RUN:-0}" == "1" ]]; then
  printf 'would submit: sbatch'
  printf ' %q' "$@" "${SCRIPT_DIR}/train.sh"
  printf '\n  DUO3_ROOT=%s\n' "${DUO3_ROOT}"
  printf '  MOVA_ROUTER_KL_WEIGHT=%s MOVA_ROUTER_KL_TEMPERATURE=%s\n' \
    "${MOVA_ROUTER_KL_WEIGHT}" "${MOVA_ROUTER_KL_TEMPERATURE}"
  printf '  trainers/mova (via %s)\n' "${SCRIPT_DIR}/train.sh"
  exit 0
fi

exec sbatch "$@" "${SCRIPT_DIR}/train.sh"
