# evaluation

Two things get measured about a UNO adapter, and they are not the same thing:

| | question | metric |
| --- | --- | --- |
| `evaluation/` | does the model still answer correctly? | accuracy, tokens per forward |
| speed | how fast does the server deliver tokens? | output tok/s, per-user tok/s |

Only the first is in this repo, under `evaluation/`. Speed numbers come from a separate harness; see
[Speed](#speed) below for why it is not vendored here.

These are plain files, not a submodule: edit them in place.

## The suite

A served benchmark suite run against one or more SGLang servers. The K2-Horizon dense settings run twelve
benchmarks (AIME-24/25/26, GPQA, GPQA-Diamond, GSM8K, HumanEval, IFEval, LiveCodeBench v6, MATH500, MBPP,
MMLU-Pro); the launcher default is eight (AIME-26, GPQA-Diamond, GSM8K, HumanEval, IFEval, MATH500, MBPP, MMLU-Pro).

```
evaluation/client.py     the pull-style dispatcher that talks to the servers
evaluation/suite.py      prompt building, resume, aggregation
evaluation/benchmarks.py the benchmarks and their prompt formats
evaluation/graders/      math, code, IFEval, LiveCodeBench, multiple choice, LLM judge
evaluation/scoring/      accuracy and TPF tables over finished runs
evaluation/data/         benchmark files; GPQA and LiveCodeBench are built on first use (python -m evaluation.data)
scripts/eval/            the Slurm side: launch.sh, client and server job bodies, grading, env.sh
scripts/<model>/eval.env one config per model: server and client flags
```

### How the client works

`evaluation/client.py` is a **pull-style dispatcher**, not a
batching implementation — continuous batching happens inside SGLang. All
benchmarks go into one shared queue; every server that registers gets
`NANO_SGLANG_MAX_CONCURRENCY` worker threads (16 per server under `eval.sh`, set
from `PER_SERVER`; the client's own default is 64) that each pull the next job and
POST it. Three consequences:

- **Servers balance themselves.** One with free slots pulls more. No scheduler.
- **Servers may join mid-run.** `discover_urls()` rescans a registry directory,
  so a node that clears the Slurm queue late still joins a suite in flight.
- **A dead server loses nothing.** After repeated failures its threads exit and
  their jobs return to the queue.

Re-submitting the same run resumes: finished generations are kept.

### Running it

```shell
export UNO_EVAL_ROOT=/shared/scratch/uno-eval    # runs, logs, caches; never $HOME
export MODEL=<exported base> ADAPTER=<exported adapter>

bash scripts/k2h-7b/eval.sh uno 8 1   # UNO, block 8: run k2h7b-b8
bash scripts/k2h-7b/eval.sh ar  8 1   # AR baseline: run k2h7b

python3 evaluation/scoring/scores.py k2h7b-b8 k2h7b
python3 evaluation/scoring/macro_grid.py k2h7b-b8 k2h7b
```

For a model without a folder, copy `scripts/k2h-7b/` and edit its `eval.env`
and the setting name on the last line of its `eval.sh`.

`MODEL` and `ADAPTER` are the HF directories from
[Export & conversion](../README.md#export--conversion) — this harness talks to a
server over HTTP and cannot read DCP checkpoints. For those, use `python -m xllm.eval` instead.

Sampling is `temperature 1.0`, `top_p 0.95`, `top_k 0`. Verification is lossless: outputs
follow the base model's sampling distribution.

`UNO_EVAL_ROOT` defaults to `${TMPDIR:-/tmp}/uno-eval`. Point it at shared storage for real runs
— never at `$HOME`.

## Speed

Throughput lives in `MBZUAI-IFM/uno-plus-eval` (SPEED-Bench and AgentX). It is
not vendored here because its core is a patch, `specdec_bench_harness.diff`,
against a third-party harness that is not in this repo: the files alone do not
run.

We report the two separately because both depend on the workload. Acceptance
length varies strongly with the data: SPEED-Bench is novel continuation,
retrieval and code completion, with no math, and is harder to draft than
GSM8K-style reasoning.

## Attribution

The suite is Apache-2.0 (`evaluation/LICENSE`). Its benchmark registry and
graders are adapted from nano-vllm-uno (`drproduck/nano-vllm-uno`, Apache-2.0);
the IFEval and LiveCodeBench graders carry their own upstream notices in
`evaluation/graders/`.
