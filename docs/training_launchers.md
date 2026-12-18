# Training Launchers

Launchers live in `scripts/<model>/` and are meant to be reusable. Keep cluster
routing outside the script: pass `--partition`, `--account`, and `--qos` at
`sbatch` time when a cluster requires them.

Every trainer parses `TrainerConf` from dot-syntax flags, where the prefix is
the config group: `--model.*` is the architecture and the adapter,
`--blockdiff.*` the block-diffusion training process. The `--blockdiff.*`
fields the launchers use are defined per trainer: `BBQXLLMBlockDiffConf` in
`xllm/training/dense.py` (dense) and `MoVAXLLMBlockDiffConf` in
`xllm/training/mova.py` (MoVA and 375B). A launcher sets these for you; the
table at the bottom of this page lists the ones worth changing.

## MoVA OpenThoughts

Convert rollout JSONL to Arrow first:

```bash
python xllm/data/prep/prepare_mova_ot3_arrow.py \
  --source-dir "$ROLLOUT_JSONL_DIR" \
  --output-root "$ARROW_ROOT" \
  --tokenizer "$TOKENIZER_DIR" \
  --seq-len 16384 \
  --rows-per-shard 256
```

Run training:

```bash
MOVA_BASE_MODEL_DIR="$BASE_MODEL_DIR" \
MOVA_TOKENIZER_DIR="$TOKENIZER_DIR" \
MOVA_DATA_DIR="$ARROW_ROOT/active" \
MOVA_SAVE_DIR="$RUN_DIR" \
MOVA_STEPS="$TRAIN_STEPS" \
sbatch --export=ALL scripts/mova-36b/train.sh
```

## K2-Horizon Dense OpenThoughts

`scripts/k2h-{0.9b,3.7b,7b}/train.sh` carry the released Uno-Plus recipe for the dense
K2-Horizon models: fixed block size 8, position-weighted TV loss, the causal head with the
confidence head, and skip-layer LoRA on about half of the layers. Each requires explicit
model, tokenizer, data, and save locations:

```bash
DATA_ROOT="$ARROW_ROOT" \
BASE_MODEL_DIR="$BASE_MODEL_DIR" \
TOKENIZER_PATH="$TOKENIZER_DIR" \
SAVE_ROOT="$SAVE_ROOT" \
sbatch --export=ALL scripts/k2h-7b/train.sh
```

PiSSA runs require `ADAPTER_INIT=pissa` and `PISSA_SOURCE_ROOT` pointing at a
PiSSA-capable trainer checkout.

## K2-Horizon-375B-A23B

```bash
K2H_BASE_MODEL_DIR="$BASE_MODEL_DIR" \
K2H_TOKENIZER_DIR="$TOKENIZER_DIR" \
K2H_DATA_DIR="$ARROW_ROOT/active" \
K2H_SAVE_DIR="$RUN_DIR" \
sbatch --export=ALL scripts/k2h-375b/train.sh
```

16 nodes x 8 GPUs at TP=8. The base checkpoint must be converted at the same
TP width; see `xllm/bridges/k2h375b/convert_hf_k2h375b_to_xllm.py`.

## Knobs

**Acceptance Length (AL) Improvement:**

| Flag | Description |
|---|---|
| `--model.rectifier_type vanilla` + `--model.rectifier_rank 256` | Enables the low-rank rectifier head over draft hidden states |
| `--model.confidence_head_alpha` | Weight on the auxiliary acceptance-confidence head (`0.0` = off) |
| `--blockdiff.block_size 8` + `--blockdiff.block_size_choices 8` | Fixed draft block size (the released dense recipe). `2,4,8` + `--blockdiff.block_size_schedule staged` gives a block-size curriculum instead |
| `--blockdiff.tv_loss_type position_decay` | Weights the TV loss at block position `j` by `exp(-j/(B-1))`, so early positions, which gate acceptance, count most (`uniform` = equal weights) |
| `--blockdiff.reset_optimizer_each_stage` | Resets Adam moments at each curriculum stage boundary |
| `--blockdiff.tv_loss_weight` | Weight on the full-vocabulary total-variation (TV) distillation loss |
| `--blockdiff.router_kl_weight` | MoE/MoVA router distillation weight (`KL(clean \|\| draft)` prior to top-k; `0` = off). MoVA/375B trainer only |
| `--blockdiff.draft_window N` | Restricts noisy draft queries to attend at most `N` clean positions back (`0` = full). MoVA/375B trainer only |

**Draft cost** — these shrink the adapter, so every draft forward is cheaper
when the model is served:

| Flag | Description |
|---|---|
| `--model.lora_skip_layer_ids` | Comma/range list of skipped layers (e.g., `"1,3,5"` or strided ranges) left on frozen base weights |
| `--model.lora_rank` / `--model.lora_alpha` | Adapter rank and scaling factor (e.g., `r=128, alpha=2048`) |
| `--model.lora_targets` | Target linear projections (`wq,wk,wv,wo,fc1,fc2,fc3`) |
| `--model.lora_expert_mode per_expert\|shared` | How many adapters a group of experts gets: one each (`per_expert`) or one for the whole group (`shared`). Only `shared` exists for routed FFN experts -- naming them in `lora_targets` with `per_expert` is an error -- so this is a real choice only for MoVA's value experts. |
| `--model.lora_tie_direct_routed` | The direct expert (`moe.fc1/fc2/fc3`, always on) reuses the routed experts' adapter instead of carrying one of its own. Requires the `experts` target. |
