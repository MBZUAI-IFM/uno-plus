<h1 align="center">
  <img src="assets/title.svg" alt="Uno-Plus" height="64">
</h1>

<p align="center">
Improved Training Recipes for Diffusion-augmented LLMs
</p>

<p align="center">
  <a href="https://lingjiechen2.github.io"><b>Lingjie Chen</b></a><sup>1,2</sup>,
  <a href="https://sites.google.com/view/chunsanhong">Chunsan Hong</a><sup>1,3</sup>,
  Ben Caffee<sup>1</sup>,
  <a href="https://j-geuter.github.io">Jonathan Geuter</a><sup>4</sup>,
  <a href="http://tonghanghang.org">Hanghang Tong</a><sup>2,*</sup>,
  <a href="https://hunterhector.github.io">Zhengzhong Liu</a><sup>1,*</sup>,
  <a href="https://s-sahoo.github.io"><b>Subham Sekhar Sahoo</b></a><sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup>Institute of Foundation Models&nbsp;&nbsp;&nbsp;
  <sup>2</sup>University of Illinois Urbana-Champaign&nbsp;&nbsp;&nbsp;
  <sup>3</sup>KAIST&nbsp;&nbsp;&nbsp;
  <sup>4</sup>Harvard University
  <br>
  <sup>*</sup>Corresponding authors
</p>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/arXiv-TBD-B31B1B.svg" alt="arXiv"></a>
  <a href="https://s-sahoo.com/uno-plus/"><img src="https://img.shields.io/badge/Project-Page-4B5563.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/IFM/uno-plus"><img src="https://img.shields.io/badge/Hugging%20Face-Uno--Plus%20Models-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="Uno-Plus Models"></a>
</p>

## Overview

We introduce `Uno-Plus`, scaling lossless diffusion speculative decoding across dense and MoE models along two complementary directions:
- **Acceptance Length Improvement**: A lightweight causal head and confidence head trained with self-generated rollouts.
- **Draft Overhead Reduction**: Skip-layer LoRA and asymmetric draft-only INT4 quantization.

Together, these designs deliver **stable acceleration** across context lengths and serving concurrencies, ahead of DFlash2 and DSpine under heavy load on Qwen3.8-27B.

In this repo, we release the code for:
- **Training**
  - A distributed **Uno** training pipeline based on **xLLM** with multi-node Slurm launchers (*Megatron version coming soon*).
  - Ready-to-use recipes for data preparation and training that turn both **dense** and **MoE / MoVA** [K2-series](#models) models into Uno models (*Qwen-series recipes coming soon*).
- **Inference**
  - A unified SGLang inference engine ([`sglang`](#inference-engine)) for the Uno algorithm, supporting all Uno models.
  - Tailored Uno system optimizations (fused MoE/MoVA LoRA kernels and draft-only INT4 quantization) for **higher serving throughput**.
- **Evaluation**
  - Transparent and easy-to-use evaluation pipelines for generation accuracy and acceptance length (AL; 2 x tokens per forward).

We also open-source all [**Uno-Plus**](https://huggingface.co/collections/IFM/uno-plus) trained **K2-series** models. Feel free to try them out for blazing-fast, lossless inference!

## Table of Contents

- [Models](#models)
- [Setup](#setup)
- [Files](#files)
- [Data preparation](#data-preparation)
- [Training](#training)
- [Export & conversion](#export--conversion)
- [Inference engine](#inference-engine)
- [Evaluation](#evaluation)
- [Citation](#citation)

## Models

Supported **K2-Horizon** models across dense, MoVA, and MoE architectures:

| Base model | Architecture | Uno-Plus adapter | Recipe |
|---|---|---|---|
| [K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B) | Dense (Static YaRN) | [K2-Horizon-0.9B-Uno-Plus](https://huggingface.co/IFM/K2-Horizon-0.9B-Uno-Plus) | [`scripts/k2h-0.9b/`](/scripts/k2h-0.9b) |
| [K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B) | Dense | [K2-Horizon-3.7B-Uno-Plus](https://huggingface.co/IFM/K2-Horizon-3.7B-Uno-Plus) | [`scripts/k2h-3.7b/`](/scripts/k2h-3.7b) |
| [K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B) | Dense | [K2-Horizon-7B-Uno-Plus](https://huggingface.co/IFM/K2-Horizon-7B-Uno-Plus) | [`scripts/k2h-7b/`](/scripts/k2h-7b) |
| [K2-Horizon-MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B) | MoVA (100 FFN + 64 Value Experts) | [K2-Horizon-MoVA-36B-A4B-Uno-Plus](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-Uno-Plus) | [`scripts/mova-36b/`](/scripts/mova-36b) |
| [K2-Horizon-375B-A23B](https://huggingface.co/IFM/K2-Horizon-375B-A23B) | MoE (192 Routed + 1 Shared Expert) | [K2-Horizon-375B-A23B-Uno-Plus](https://huggingface.co/IFM/K2-Horizon-375B-A23B-Uno-Plus) | [`scripts/k2h-375b/`](/scripts/k2h-375b) |

Each recipe folder in [`scripts/`](/scripts) provides `train.sh`, `serve.sh`, and `eval.sh`.

## Setup

### Automated Slurm build (recommended)

On a Slurm cluster, [`scripts/build_env.sbatch`](/scripts/build_env.sbatch) provisions the complete toolchain (`uv` Python 3.12 venv, conda `nvcc 12.8` + `g++ 13`, PyTorch `2.9.0+cu128`, FlashAttention-2, and the compiled `xllm_extension` CUDA kernels) idempotently on a CPU node:

```shell
# Build the environment on a CPU node (override partition / account as needed)
sbatch --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION scripts/build_env.sbatch

# Activate the runtime environment in interactive sessions or job scripts
source scripts/env.sh

# (Optional) Verify CUDA, torch, flash-attn, and xllm_extension on a GPU node
bash scripts/env.sh --doctor
```

<details>
<summary><b>Manual installation</b> (for machines without Slurm)</summary>

Manual builds require Python **3.12**, PyTorch **2.9.0+cu128**, and **nvcc 12.8** on `PATH`. Install PyTorch first so `setup.py` can compile `xllm_extension` against it (run step 3 on a build/compute node rather than a shared login node):

```shell
# 1. Create venv + install PyTorch (cu128)
uv venv --python 3.12 ~/envs/uno-plus && source ~/envs/uno-plus/bin/activate
uv pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 triton==3.5.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 2. Install Python dependencies (flash-attn needs torch at build time, so install it last)
uv pip install -r <(grep -vi '^flash[-_]attn' requirements.txt)
uv pip install flash-attn==2.8.3 --no-build-isolation pytest

# 3. Compile and install xllm + its CUDA extension (~25 min with MAX_JOBS=16)
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=16        # 9.0 = H100/H200
uv pip install -e . --no-build-isolation --config-settings editable_mode=compat

# 4. Smoke check (import torch first so libc10 is loaded)
python -c "import torch, flash_attn, xllm, xllm_extension.ops; print('ok')"
```

</details>

<details>
<summary><b>(Optional) Build CUDA 12.8 toolkit with conda</b></summary>

The pip wheel `nvidia-cuda-nvcc-cu12` ships only `ptxas` (not `nvcc`), so it cannot compile CUDA extensions. Without `nvcc 12.8`, PyTorch `cu128` aborts on host CUDA version mismatch. Some cluster images also ship `gcc` without `cc1plus`, requiring `g++` from conda-forge.

Run this between step 1 and step 3 above:

```shell
conda create -y -p ~/envs/cuda128 --override-channels -c conda-forge \
    "cuda-nvcc=12.8.93" "cuda-cudart-dev=12.8.*"
conda create -y -p ~/envs/toolchain --override-channels -c conda-forge "gxx=13"

# Create a standard CUDA_HOME/{bin,include,lib64} symlink shim over conda's layout
mkdir -p ~/envs/cuda128-home && cd ~/envs/cuda128-home
ln -sfn ../cuda128/bin bin; ln -sfn ../cuda128/nvvm nvvm
ln -sfn ../cuda128/targets/x86_64-linux/include include
ln -sfn ../cuda128/targets/x86_64-linux/lib lib64; ln -sfn ../cuda128/targets/x86_64-linux/lib lib
cd -
export CUDA_HOME=~/envs/cuda128-home
export PATH=~/envs/cuda128-home/bin:~/envs/toolchain/bin:$PATH
export LD_LIBRARY_PATH=~/envs/cuda128/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
nvcc --version | tail -1                           # expect release 12.8

# Link cuBLAS/cuSPARSE/NVTX headers bundled with PyTorch's cu128 wheels
INC=~/envs/cuda128/targets/x86_64-linux/include
for e in "$VIRTUAL_ENV"/lib/python3.12/site-packages/nvidia/*/include/*; do
  [ -e "$INC/$(basename "$e")" ] || ln -s "$e" "$INC/"
done
ls "$INC"/cusparse.h "$INC"/cublas_v2.h "$INC"/nvtx3 >/dev/null
```

</details>

<details>
<summary><b>(Optional) FlashAttention-3</b></summary>

FlashAttention-3 (Hopper) is optional. The MoVA and K2-Horizon-375B launchers probe for `flash_attn_3` and set `ENABLE_FLASH_ATTENTION_3=TRUE` only when its kernels load; do not export `ENABLE_FLASH_ATTENTION_3=TRUE` manually unless `flash_attn_3` is installed.

</details>

<details>
<summary><b>(Optional) Slurm setup</b></summary>

The per-model `train.sh` launchers in [`scripts/`](/scripts) leave cluster-specific routing directives (`--account`, `--partition`, `--qos`) unset so you can pass them directly on the `sbatch` command line. The same applies to [`scripts/build_env.sbatch`](/scripts/build_env.sbatch) and [`scripts/mova-36b/train_16node.sbatch`](/scripts/mova-36b/train_16node.sbatch):

```shell
sbatch \
    --account=YOUR_ACCOUNT \
    --partition=YOUR_PARTITION \
    --qos=YOUR_QOS \
    --export=ALL \
    scripts/<model>/train.sh
```

</details>

## Files

```text
uno-plus/
├── scripts/               # Start here. Every launcher, one folder per model.
│   ├── env.sh             # training environment setup (source it before launching)
│   ├── build_env.sbatch   # builds that environment
│   ├── serve.sh           # start the engine on an exported base + adapter
│   ├── eval/              # the accuracy-suite jobs behind every eval.sh
│   ├── export/            # MoVA DCP -> HuggingFace export job
│   ├── k2h-0.9b/  k2h-3.7b/  k2h-7b/  mova-36b/
│   └── k2h-375b/
│       ├── train.sh       # the full Slurm training recipe for this model
│       ├── serve.sh       # serve.sh above, with this model's server flags
│       ├── eval.sh        # run the benchmark suite against that server (12 benchmarks for the dense K2-Horizon models)
│       ├── eval.env       # this model's server and client settings for eval.sh
│       └── README.md      # this model's recipe, nodes, and eval config
├── xllm/                  # The training framework: FSDP, TP/CP, MoE/MoVA, LoRA, kernels;
│                          #   `xllm/training/` holds the dense and MoVA trainers;
│                          #   `python -m xllm.eval` evaluates a DCP checkpoint;
│                          #   `xllm/bridges/` converts and exports checkpoints (HF <-> xLLM);
│                          #   `xllm/data/prep/` turns rollouts into Arrow training shards
├── evaluation/            # The served benchmark suite (Python), its graders and data builders
├── sglang/                # The SGLang inference engine, vendored in-tree
├── docs/                  # Arrow conversion, launcher, and reproduction guides
├── train_dense.py         # Training entry point: dense K2-Horizon (0.9B / 3.7B / 7B)
├── train_mova.py          # Training entry point: MoVA-36B-A4B
├── train_k2h375b.py       # Training entry point: K2-Horizon-375B-A23B
├── generate.py            # Minimal client for a running server
└── tests/                 # Unit tests
```

## Data preparation

Training consumes input-aligned PyArrow IPC shards (`input_ids`, `labels`, `attention_mask`), where prompt positions carry `labels = -100` so block-diffusion noise and distillation losses apply strictly to assistant tokens:

```shell
# 1. Self-generated SGLang rollouts (JSONL) -> input-aligned Arrow shards
python xllm/data/prep/prepare_mova_ot3_arrow.py \
    --source-dir /path/to/rollout_jsonl \
    --output-root /path/to/arrow_shards \
    --tokenizer /path/to/tokenizer \
    --seq-len 16384 \
    --rows-per-shard 256

# 2. OpenThoughts3 Parquet conversations -> tokenized Arrow shards
python xllm/data/prep/prepare_openthoughts_arrow.py \
    --in_dir /path/to/openthoughts_parquet \
    --out_dir /path/to/arrow_shards \
    --tokenizer_dir /path/to/tokenizer \
    --seq_len 4096 \
    --num_proc 48
```

Additional utilities for domain-filtered rollouts and multi-corpus weight calculation live in [`xllm/data/prep/`](/xllm/data/prep); see [`docs/mova_ot3_arrow.md`](/docs/mova_ot3_arrow.md) for manifest layout and step-count sizing.

## Training

> [!IMPORTANT]
> Before launching training, convert the HuggingFace base model into a native **xLLM** checkpoint matching your target tensor-parallel width (see [Export & conversion](#export--conversion)).

Each launcher in [`scripts/`](/scripts) carries one model's full recipe. Set
the four directories it reads and submit it. The dense launchers read
`BASE_MODEL_DIR` / `TOKENIZER_PATH` / `DATA_ROOT` / `SAVE_ROOT`; the MoVA and 375B
launchers read the same four under `MOVA_*` and `K2H_*` names (see
[`docs/training_launchers.md`](/docs/training_launchers.md)):

```shell
source scripts/env.sh

BASE_MODEL_DIR=/path/to/xllm/k2h-7b-tp1 \
TOKENIZER_PATH=/path/to/K2-Horizon-7B \
DATA_ROOT=/path/to/arrow_4k \
SAVE_ROOT=/path/to/runs/k2h-7b \
sbatch --export=ALL scripts/k2h-7b/train.sh
```

See [`docs/training_launchers.md`](/docs/training_launchers.md) for MoE/MoVA environment variables and custom training flags.

## Export & conversion

### 1. Before training: HuggingFace → `xLLM` base checkpoint

Convert the frozen HuggingFace checkpoint into a TP-partitioned **xLLM** DCP checkpoint (`full_model.tp*`) matching your training `--model_parallel_size`:

```shell
# Dense K2-Horizon (TP=1): HF -> .pt state dict -> xLLM DCP
python -m xllm.bridges.huggingface.hf_to_xllm_main convert \
    --hf_dir /path/to/K2-Horizon-7B \
    --torch_dir /path/to/tmp_pt
python xllm/bridges/convert_checkpoint_format.py torch2fsdp \
    /path/to/xllm/k2h-7b-tp1 /path/to/tmp_pt 1

# MoVA / MoE K2-Horizon (use convert_hf_k2h375b_to_xllm.py --tp-size 8 for 375B)
python xllm/bridges/mova/convert_hf_mova_to_xllm.py \
    --hf-dir /path/to/K2-Horizon-MoVA-36B-A4B \
    --output-dir /path/to/xllm/k2mova-36b-tp2 \
    --tp-size 2
```

### 2. After training: `xLLM` DCP → HuggingFace adapter

Export trained **xLLM** DCP checkpoints (including LoRA-only checkpoints) back to HuggingFace format for SGLang serving:

```shell
# Dense K2-Horizon DCP -> HuggingFace checkpoint
python xllm/bridges/huggingface/convert_blockdiff_dcp_to_hf_k2v3.py \
    --checkpoint_dir /path/to/runs/k2h-7b/checkpoints/checkpoint_0009375 \
    --base_model_dir /path/to/K2-Horizon-7B \
    --output_dir /path/to/hf_exports/k2h-7b-uno-plus \
    --save_dtype bfloat16

# K2-Horizon-MoVA-36B-A4B DCP -> HuggingFace weights & adapters
python xllm/bridges/mova/export_mova_dcp_to_hf.py \
    --checkpoint-dir /path/to/runs/k2mova-36b/checkpoints/checkpoint_0009375 \
    --base-model-dir /path/to/xllm/k2mova-36b-tp2 \
    --source-hf-dir /path/to/K2-Horizon-MoVA-36B-A4B \
    --output-dir /path/to/hf_exports/k2mova-36b-uno-plus \
    --mode both
```

See [`xllm/bridges/mova/README.md`](/xllm/bridges/mova/README.md) and [`xllm/bridges/huggingface/README.md`](/xllm/bridges/huggingface/README.md) for verification flags and generic full-model conversion.

## Inference engine

Exported adapters are served by our unified SGLang engine, vendored in-tree under [`sglang/`](/sglang) (no separate checkout: `scripts/serve.sh` puts `sglang/python` on `PYTHONPATH`). Launch the model server and run generation:

```shell
MODEL=<exported base> ADAPTER=<exported adapter> bash scripts/k2h-7b/serve.sh
python generate.py --prompt "Write a haiku about GPUs." --chat
```

The engine needs its own Python environment, separate from the training one: the compiled libraries pinned in
[`sglang/python/pyproject.toml`](/sglang/python/pyproject.toml) (`torch==2.14.1`, `sglang-kernel==0.4.9`,
`flashinfer_python==0.7.1`). `serve.sh` and `eval.sh` use the first `python` on `PATH`; with an older
`sglang-kernel` the server exits at startup with a version error.

## Evaluation

### 1. Native checkpoint evaluation (`xLLM` DCP)

Score a DCP checkpoint directly, mid-training, with no conversion to HuggingFace:

```shell
torchrun --nproc_per_node=8 -m xllm.eval \
    --checkpoint_dir /path/to/checkpoint \
    --base_model_dir /path/to/xllm_base \
    --dump_dir /path/to/eval_out \
    --valid.tasks_root_dir /path/to/eval_tasks \
    --valid.tasks_str gsm8k,math
```

### 2. Served benchmark evaluation (`SGLang`)

For the dense K2-Horizon models, evaluate accuracy and acceptance length across twelve benchmarks (AIME-24/25/26, GPQA, GPQA-Diamond, GSM8K, HumanEval, IFEval, LiveCodeBench v6, MATH500, MBPP, and MMLU-Pro) against SGLang servers that `eval.sh` starts itself; the run is graded automatically when generation finishes. Most benchmark data ships in [`evaluation/data/`](/evaluation/data). GPQA and LiveCodeBench are built on first use from their pinned public sources; GPQA is gated, so accept its terms on the [Hugging Face Hub](https://huggingface.co/datasets/Idavidrein/gpqa) and run `huggingface-cli login` first:

```shell
export UNO_EVAL_ROOT=/shared/scratch/uno-eval    # runs, logs, caches; never $HOME
huggingface-cli download IFM/K2-Horizon-7B --local-dir ./K2-Horizon-7B
huggingface-cli download IFM/K2-Horizon-7B-Uno-Plus --local-dir ./K2-Horizon-7B-Uno-Plus
export MODEL=$PWD/K2-Horizon-7B ADAPTER=$PWD/K2-Horizon-7B-Uno-Plus

bash scripts/k2h-7b/eval.sh uno 8 1             # 1 server node, Uno-Plus linear, block 8
bash scripts/k2h-7b/eval.sh ar  8 1             # the AR baseline, same questions
python3 evaluation/scoring/scores.py k2h7b-b8 k2h7b   # once both runs finish
```

See [`evaluation/README.md`](/evaluation/README.md) for custom server configurations, grading details, TPF tables, and throughput benchmark references.

## Citation

```bibtex
@misc{unoplus2026,
      title={Uno-Plus: Improved Training Recipes for Diffusion-augmented LLMs},
      author={Lingjie Chen and Chunsan Hong and Ben Caffee and Jonathan Geuter and Hanghang Tong and Zhengzhong Liu and Subham Sekhar Sahoo},
      year={2026},
      howpublished={\url{https://github.com/MBZUAI-IFM/uno-plus}},
}
```
