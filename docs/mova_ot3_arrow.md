# MoVA OpenThoughts Arrow Training

The preparation tool reads completed SGLang rollout JSONL files containing `messages` (or `prompt`), `reasoning`, `answer`, and `finish_reason`. It writes input-aligned Arrow shards: prompt labels are `-100`; assistant reasoning and answer tokens are training targets.

Convert the rollout directory:

```bash
python tools/data_prep/prepare_mova_ot3_arrow.py \
  --source-dir "$ROLLOUT_JSONL_DIR" \
  --output-root "$ARROW_ROOT" \
  --tokenizer "$TOKENIZER_DIR" \
  --seq-len 16384 \
  --rows-per-shard 256
```

The active shards are written under `$ARROW_ROOT/active`, alongside `manifest.json` and `COMPLETED`. Check `rows_emitted` in the manifest and set training steps to approximately `rows_emitted / 128` for one pass.

Launch single-span training after activating a compatible xLLM runtime and setting the model, tokenizer, Arrow, and output directories:

```bash
MOVA_BASE_MODEL_DIR="$BASE_MODEL_DIR" \
MOVA_TOKENIZER_DIR="$TOKENIZER_DIR" \
MOVA_DATA_DIR="$ARROW_ROOT/active" \
MOVA_SAVE_DIR="$RUN_DIR" \
MOVA_STEPS="$TRAIN_STEPS" \
sbatch --export=ALL examples/mova-36b/train_singlespan.sh
```

The single-span launcher defaults to 8 nodes, TP=2, FSDP=16, global batch 128, 16K context, and staged block sizes 2/4/8. Pass site-specific Slurm account, partition, and QoS options at submission time. Set `MOVA_RESUME=true` to resume from the run directory's latest checkpoint.

For a short single-span speed test, use the same launcher and set:

```bash
MOVA_STEPS=30 \
MOVA_REQUIRE_COMPLETE_DATA=false \
MOVA_DISABLE_CHECKPOINTING=true \
sbatch --export=ALL examples/mova-36b/train_singlespan.sh
```

The multispan launcher remains available at `examples/mova-36b/train.sh` for full-sequence multi-span experiments.

Loss and training metrics are written to `$MOVA_SAVE_DIR/metrics.train.jsonl`; TensorBoard logs are under `$MOVA_SAVE_DIR/tb`. W&B logging is disabled by default; set `MOVA_LOG_WANDB=true` and configure W&B in the runtime environment to enable it.

MoVA trainer support was adapted from [LLM360/xllm-archived](https://github.com/LLM360/xllm-archived) and lives in this repository; the launcher does not load trainer code from that repository.

The generic dense HF-to-xLLM bridge rejects MoE models. Convert the supported MoVA-36B HF artifact with the dedicated converter before training:

```bash
python tools/convert_hf_mova_to_xllm.py \
  --hf-dir "$HF_MODEL_DIR" \
  --output-dir "$BASE_MODEL_DIR"
```

Use `--validate-only` to check the HF config, complete weight-key coverage, and shard layout without writing the TP2 checkpoint. The full conversion keeps the base weights in FP32 and requires enough CPU memory and disk space for the HF source plus two TP partitions.
