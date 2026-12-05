# Native checkpoint evaluation: selection and training-side diagnosis

Math-500 / AIME24 / AIME25 / HumanEval / MBPP on TP-sharded LoRA checkpoints,
read straight out of the xLLM DCP. Run from the repository root after sourcing
`scripts/env.sh`; task data lives in `tools/native_eval/tasks/`. Built for the
MoVA 16-node production run, used for dense checkpoints since.

## What it is for

**Choosing a checkpoint.** The serving engine cannot read a DCP, and exporting
is expensive -- on 375B, 148 GB of one export is a byte-identical copy of the
base. Comparing steps 72 / 108 / 144 here is one job instead of three exports
and three servers.

**Diagnosing the training side.** This path runs the *same* model code as the
trainer, so a mismatch between how the adapter is trained and how it is decoded
shows up as a wrong generation rather than as a discrepancy between two
implementations. That is how the LoRA-mask bug in `EVAL_PROGRESS.md` milestone 3
was found: training applies LoRA only on the noisy draft block, the decoder
applied it everywhere, and every LoRA checkpoint decoded garbage from token 1
while the base control was clean. The serving engine is a second implementation
of the same algorithm and cannot localise a fault like that.

## What it is not for

**Numbers you report.** Those come from `evaluation/` against
`engine/sglang`. Three properties of this path make its numbers
unsafe to carry across configurations:

* A task's decode window is the shortest and longest prompt over **all** ranks,
  so the GPU count moves the score. Measured on 16 GSM8K questions with a 3.7B
  checkpoint: one GPU 75.00, eight GPUs 68.75, differing on 7 of the 16
  generations. A single GPU reproduces the eight-GPU number exactly when it runs
  the same batch size under the same window, so this is not a distribution
  effect -- it is tensor shapes moving bf16 argmax on near-ties.
* `nfes` (and any tokens-per-forward derived from it) depends on batch
  composition and on a random initial canvas that is not seeded per batch. Same
  16 questions, batch size 16 -> 1: 584 / 570 / 549.5 / 531.5 / 500.4, a 17%
  spread, while accuracy stays at 75.00 throughout.
* A run is deterministic and repeats its own number, so a *fixed* configuration
  is fine for ranking checkpoints against each other. Only comparisons across
  GPU count or batch size are invalid.

## What runs what
- **Submit one checkpoint in one mode:** `evalsys_submit_masked.sh <ckpt_dir> <label> verified`. It runs `evalsys_eval.sbatch` on 1 node, TP=2, dp=4.
- **Env knobs:** `TASKS`, `BS`, `GENLEN`, `EVALSYS_DRAFT_BS` (forced block size), `EVALSYS_STOP_IMEND`.
- **Entry point:** `evalsys_eval_entry.py`. It wraps the repo's `eval.py` and does three things:
  - registers the chat/code tasks (`evalsys_math500_task.py`, `evalsys_chat_tasks.py`, `evalsys_code_tasks.py`);
  - reloads LoRA-only checkpoints over the base model (`evalsys_lora_only_reload.py`);
  - installs the masked LoRA-draft decoder (`evalsys_masked_generate.py`, modes `ar` / `verified` / `unverified`).
- **Scoring:**
  - `evalsys_rescore_imend.py`: math accuracy and tokens/forward up to `<|ifm|im_end|>`.
  - `evalsys_score_code.sbatch` / `evalsys_score_code.py`: offline pass@1 for HumanEval/MBPP. It runs on the cpuonly partition, because it executes model-written code.
  - `evalsys_summarize_masked.py`: summary table.
- **Task data** (`tasks/`): `aime24c`, `aime25c`, `math500c`, `humanevalc`, `mbppc`, plus the raw HumanEval/MBPP sources the code tasks are built from.
- **Run log:** `EVAL_PROGRESS.md`, with every eval job, its settings and its results by milestone.

Settings for the reported numbers: greedy, `GENLEN 6144`, batch 64 per data-parallel rank, verified mode, stop at `<|ifm|im_end|>`.

A cleaned-up version of the decoder, with LoRA-only reload built in, is in PR #2 as `xllm/decoding/masked.py` (`--valid.decoder masked`).
