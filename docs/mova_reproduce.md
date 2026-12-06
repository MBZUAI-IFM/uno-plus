# Reproducing the MoVA 16-node training run

> **This repo** holds the production launcher and environment files (`scripts/mova-36b/train_16node.sbatch`,
> `scripts/env.sh`, `scripts/build_env.sbatch`, `docs/mova_env/pip-freeze.txt` and
> `docs/mova_env/versions.txt`). `scripts/mova-36b/train_16node.sbatch` sources
> `scripts/env.sh` and runs `scripts/mova-36b/train.sh` from the checkout it is submitted
> from, reading model, data, and output directories relative to `H=${PROD_HOME:-$HOME}`.


The production run (MoVA-36B block-diffusion LoRA, 16 nodes x 8 H200, 9375 steps,
last job 2586246) is pinned by three things: code, launcher, environment.

## Code

- Repo: https://github.com/s-sahoo/duo3
- Branch: `mova-prod16-snapshot`
- Commit: `3ce95a1119d17ace7cbc878c7043979f8bc54548`
  (= `hf-bbq-trainer@6d20bda` plus the four working-tree edits production ran with:
  `scripts/mova-36b/train.sh`, `train_mova_xllm_lora_sharded.py` (now `xllm/training/mova.py`),
  `xllm/distributed/slurm.py`, `xllm/models/build.py`. Cleaned-up versions are in PR #2.)
- `scripts/env.sh` sets `MOVA_SRC` and `PYTHONPATH` to the repository checkout automatically.

## Launcher

- `scripts/mova-36b/train_16node.sbatch` sources `scripts/env.sh` and runs `bash scripts/mova-36b/train.sh` from the repository checkout.
- Key settings (see the header comment in `scripts/mova-36b/train_16node.sbatch` for the reason behind each):
  16 nodes, `--mem=1500G`, GBS 128, MB 1, `FIXED_PAD=0`, `LAYERWISE_SKIP_INTERVAL=3`,
  `SAVE_BASE_WEIGHTS=false` (LoRA-only checkpoints), `DCP_FOR_OPTIMIZER=true`,
  `MOVA_STEPS=9375`, dump freq 36, NCCL timeout 1800 s.
- The launcher now also turns on the trainer speedups by default (`PROD_FAST=1`: grouped
  GEMMs, frozen-weight FSDP units, faster checkpoints, `LAYERWISE_SKIP_INTERVAL=2`; about 2x
  faster per step, 10.87 -> 5.51 s/step). The 9375-step run did not have them; submit with `PROD_FAST=0` to reproduce its
  settings exactly.

## Inputs (as set in `scripts/mova-36b/train_16node.sbatch`, `H=${PROD_HOME:-$HOME}`)

| What | Path |
|---|---|
| Data | `$H/arrow/mova-ot3-4k-s16384/active` |
| Base model (xLLM format) | `$H/models/xllm/k2mova-36B-a4B` |
| Tokenizer | `$H/models/hf/K2-Horizon-MoVA-36B-A4B` |
| Save dir | `$H/runs/prod-16node` (override: `PROD_DIR`) |
| torch.compile cache | `$H/runs/prod-16node-compile-cache` (override: `PROD_COMPILE_CACHE_DIR`) |

W&B: the launcher optionally reads an API key from `~/.config/wandb/api.key` at run time
(override: `PROD_WANDB_KEY_FILE`); the key is not stored in this repo.
Entity/project default to `mbzuai-llm` / `dllms`.

## Environment

- venv: `$HOME/envs/xllm-mova` (uv, Python 3.12.13), plus the
  conda prefixes `envs/cuda128` (nvcc 12.8.93), `envs/toolchain` (gcc/g++ 13.4.0)
  and the `envs/cuda128-home` CUDA_HOME shim, all wired up by `mova_build/env.sh` (in-repo version: `scripts/env.sh`).
- Rebuild with `scripts/build_env.sbatch` (torch 2.9.0+cu128, triton 3.5.0, flash-attn 2.8.3,
  then `uv pip install -e .` of this checkout, which builds `xllm_extension`
  with its bundled TransformerEngine). Then pin to `docs/mova_env/pip-freeze.txt`
  (`uv pip install --python envs/xllm-mova/bin/python -r docs/mova_env/pip-freeze.txt`,
  skipping the `-e` and `flash-attn-3 @ file://` lines).
- flash-attn 3 was built from source by `fa_install.sbatch`
  (`fa3_src/flash-attention` at commit `616b0e8abab13b87b01525b3916d5a863ab02ae0`).
  The wheel is kept, untracked, at
  `fa3_wheels/flash_attn_3-3.0.0-cp310-abi3-linux_x86_64.whl`
  (sha256 `38586afef8214c69986f7b014417cc511c3747cfcba1f6cc8c8a105049a1dce5`).
  Production selected FA3 (`ENABLE_FLASH_ATTENTION_3=TRUE` in job 2586246's log).
- `docs/mova_env/versions.txt` records python, torch, CUDA, cuDNN, NCCL, triton,
  flash-attn, nvcc and gcc versions. Verify a rebuilt env with `bash scripts/env.sh --doctor`
  (the doctor) on a GPU node.

## Resuming

`MOVA_SAVE_DIR` is stable, so resubmitting picks up the latest checkpoint in it:

```bash
sbatch scripts/mova-36b/train_16node.sbatch                # PROD_RESUME defaults to true -> MOVA_RESUME=true
PROD_UNTIL=<step> sbatch scripts/mova-36b/train_16node.sbatch   # stop at a given step (default 9375)
```

`PROD_RESUME=false` starts fresh. `scripts/mova-36b/train.sh` refuses to start fresh
on a save dir that already has a `config.json`. Resume also restores the
dataloader position (`--restore_dataloader_position true`).

## Final checkpoints

- `$H/runs/prod-16node/checkpoints/`: `checkpoint_0009324`, `checkpoint_0009360`,
  `checkpoint_0009375` (final step, LoRA-only).
- `$H/runs/eval-snapshots/checkpoint_0009375`: a hardlinked copy of the final
  checkpoint, used for evals.
