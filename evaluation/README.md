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

An 8-benchmark suite — AIME-26, GPQA-Diamond, GSM8K, HumanEval, IFEval,
MATH500, MBPP, MMLU-Pro — run against one or more SGLang servers.

```
evaluation/client.py     the pull-style dispatcher that talks to the servers
evaluation/suite.py      prompt building, resume, aggregation
evaluation/benchmarks.py the 8 benchmarks and their prompt formats
evaluation/graders/      math, code, IFEval, LiveCodeBench, multiple choice, LLM judge
evaluation/slurm/        server and client job bodies
evaluation/scoring/      accuracy and TPF tables over finished runs
evaluation/configs/      one .env per setting (three templates provided)
evaluation/env.sh        UNO_REPO / UNO_EVAL_ROOT
data/                    the 8 benchmark files, 23 MB
```

### How the client works

`evaluation/client.py` is a **pull-style dispatcher**, not a
batching implementation — continuous batching happens inside SGLang. All
benchmarks go into one shared queue; every server that registers gets
`NANO_SGLANG_MAX_CONCURRENCY` worker threads (default 64) that each pull the
next job and POST it. Three consequences:

- **Servers balance themselves.** One with free slots pulls more. No scheduler.
- **Servers may join mid-run.** `discover_urls()` rescans a registry directory,
  so a node that clears the Slurm queue late still joins a suite in flight.
- **A dead server loses nothing.** After repeated failures its threads exit and
  their jobs return to the queue.

Re-submitting the same run resumes: finished generations are kept.

### Running it

```shell
source evaluation/env.sh                 # sets UNO_REPO / UNO_EVAL_ROOT
cp evaluation/configs/k2h7b.env evaluation/configs/mysetting.env
$EDITOR evaluation/configs/mysetting.env # point MODEL / ADAPTER at your export

bash evaluation/pool_suite.sh mysetting uno 8 1   # UNO, block 8
bash evaluation/pool_suite.sh mysetting ar  8 1   # AR baseline

python3 evaluation/scoring/scores.py mysetting-b8
python3 evaluation/scoring/macro_grid.py pool-mysetting-b8
```

`MODEL` and `ADAPTER` are the HF directories from
[Export & conversion](../README.md#export--conversion) — this harness talks to a
server over HTTP and cannot read DCP checkpoints. For those, use `eval.py` and `tools/native_eval/` instead.

Sampling is `temperature 1.0`, `top_p 0.95`, `top_k 0`. That is the evaluation
protocol, not greedy; the bit-exact parity claim holds under greedy only.

`UNO_EVAL_ROOT` defaults to `$TMPDIR`. Point it at shared storage for real runs
— never at `$HOME`.

## Speed

Throughput lives in `MBZUAI-IFM/uno-plus-eval` (SPEED-Bench and AgentX). It is
not vendored here because its core is a patch, `specdec_bench_harness.diff`,
against a third-party harness that is not in this repo: the files alone do not
run.

Keeping the two apart is also the honest thing to do. On one K2 checkpoint at
block 8, the same adapter scored an accepted length of 6.0 on GSM8K and 3.68 on
SPEED-Bench — a 1.56x speedup against a 0.90x slowdown. The gap is the data, not
the model: SPEED-Bench is novel continuation, retrieval and code completion,
with no math. Putting both in one table would mislead.

## Attribution

The suite is Apache-2.0 (`evaluation/LICENSE`). Its benchmark registry and
graders are adapted from nano-vllm-uno (`drproduck/nano-vllm-uno`, Apache-2.0);
the IFEval and LiveCodeBench graders carry their own upstream notices in
`evaluation/graders/`.
