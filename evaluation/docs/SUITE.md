# The benchmark suite

Benchmark evaluation of UNO speculative decoding served by SGLang. The engine defaults to the one vendored in
this repository and can be swapped per setting; the suite itself is the client, the benchmark registry, the data
builders and the graders.

## Quick start: the pull suite

`scripts/<model>/eval.sh` runs its benchmarks in one shared queue. The dense K2-Horizon settings run twelve
(`aime24 aime25 aime26 gpqa gpqa_diamond gsm8k humaneval ifeval lcbv6 math500 mbpp mmlu_pro`); the launcher
default is eight (`aime26 gpqa_diamond gsm8k humaneval ifeval math500 mbpp mmlu_pro`).

    # usage: eval.sh [uno|ar] [BLOCK=8] [NODES=1]  |  eval.sh add ...  |  eval.sh grade RUN [--partial]
    bash scripts/k2h-7b/eval.sh uno 8 1                            # UNO linear, block 8
    TREE_TOPK=16 TREE_NODES=16 bash scripts/k2h-7b/eval.sh uno 8 1  # UNO tree 8-16-16
    bash scripts/k2h-7b/eval.sh ar 8 1                             # AR baseline (BLOCK unused)

Each `eval.sh` passes its setting name (`k2h7b` here) and its `eval.env` to
`scripts/eval/launch.sh`. The run name is chosen for you:

| mode | run |
|---|---|
| UNO linear | `<setting>-b<BLOCK>` |
| UNO tree | `<setting>-tree-b<BLOCK>-k<TREE_TOPK>-q<TREE_NODES>` |
| AR | `<setting>` |

What gets submitted: one CPU client job first (8 cores, 16 GB), then `NODES` exclusive 8×GPU server
nodes that start only once the client runs (`--dependency=after`). Each node starts `NGPU / TP` servers
(default 8 servers at TP 1, 16 concurrent requests each); the client waits up to 4 h for the first server
to register and pulls from every registered server, so nodes can join a run in flight
(`eval.sh add ...`). When every benchmark is generated, the client stops the servers and grades the run.
Submitting again with the same arguments resumes: finished generations are kept. Cluster routing goes in
`CLIENT_SBATCH_ARGS` / `SERVER_SBATCH_ARGS`.

Client sampling (`scripts/eval/client.sbatch`): temperature 1.0, top-p 0.95, top-k 0, at most 131072
new tokens, context 147456 (`CONTEXT_LENGTH` in the setting; the 0.9B uses context 131072, at most 114688 new
tokens and stop ids `1,64019`). Stop ids and chat-template kwargs come from the setting
(`CLIENT_STOP_TOKEN_IDS`, `CLIENT_CHAT_TEMPLATE_KWARGS`), defaulting to K2-Horizon's.

Results of a finished (or running) run:

    python3 evaluation/scoring/scores.py <setting>-b8      # accuracy, TPF and pooled AL per benchmark
    python3 evaluation/scoring/macro_grid.py <setting>-b8  # macro accuracy and macro TPF over the run's benchmarks
    python3 evaluation/scoring/live_tpf.py                 # TPF of runs still in flight

Runs launched before the rename sit under `runs/pool-<run>/`; `scores.py` still finds them by `<run>`.

## TPF

Per benchmark, TPF = sum(output tokens) / sum(decoder forwards) over every sequence of that benchmark,
read from the per-sequence stats in `generations.jsonl` (the same definition as the client's
`forward_weighted_mean_sequence_tpf`). The macro metric is the unweighted mean of the per-benchmark TPFs
over the run's benchmarks, including length-truncated sequences. The model cards report the pooled acceptance
length, AL = 2 x sum(accepted tokens) / sum(forwards) over all benchmarks. A per-sequence average
(`unweighted_mean_sequence_tpf`) differs by up to 35% and is not the table metric.

## Provenance

Derived from nano-vllm-uno (Apache-2.0, `drproduck/nano-vllm-uno`, branch `uno-evals-rectifier`,
commit `e33fa62`):

- `evaluation/graders/` — benchmark registry, prompt/budget logic and graders, copied with only the
  import prefix changed. Google's IFEval checker is vendored alongside in `evaluation/ifeval_lib/`.
- `evaluation/suite.py` — suite preparation and result helpers, extracted from nano's
  `pull_suite.py` without its engine and worker code.
- `evaluation/client.py` — the SGLang OpenAI-server client, imports rewired.
- `evaluation/tests/test_client.py` — nano's test, rewired.

Everything under `evaluation/scoring/` and `scripts/eval/`, and every `eval.env`, is ours. One grading change from nano: MBPP is scored only on
the text after `</think>`, as HumanEval already was.

## Layout

| path | what |
|---|---|
| `evaluation/graders/` | the graders: math_verify, code/LCB execution, IFEval, multiple choice, LLM judge |
| `evaluation/suite.py`, `evaluation/client.py` | suite preparation and the server client |
| `evaluation/scoring/` | the analysis/table scripts |
| `scripts/eval/` | launcher, Slurm jobs and grading |
| `scripts/<model>/eval.env` | one file per evaluated setting: model, adapter, engine repo, server and client flags |
| `evaluation/tests/` | unit tests (pull runner, official stats, resume, manifest, server discovery) |

## Paths

Runs, logs and caches are written outside the repository. The one exception is benchmark data: the gated or
non-redistributed sets (GPQA, GPQA-Diamond, LiveCodeBench v6) are built on first use into `evaluation/data/`
(git-ignored), or into `DATA_ROOT_OVERRIDE` when set. The roots, all overridable; `env.sh` sets them:

| variable | default | what |
|---|---|---|
| `UNO_REPO` | the repository root | the harness itself, for scripts that source or exec each other |
| `UNO_EVAL_ROOT` | `$TMPDIR/uno-eval` | runs, logs and caches — point it at shared storage for real runs, never at `$HOME` |
| `SGLANG_REPO` | `sglang` | the engine whose `python/` goes on `PYTHONPATH` |
| `DATA_ROOT_OVERRIDE` | `evaluation/data/` | benchmark data; read by `scripts/eval/client.sbatch` and written by `python -m evaluation.data` |
| `NLTK_DATA` | `$UNO_EVAL_ROOT/nltk_data` | NLTK resources for the IFEval grader |

Four kernel/module caches default into `$UNO_EVAL_ROOT/cache/`, so nothing is
written to anyone's home: `FLASHINFER_WORKSPACE_BASE`, `SGLANG_CACHE_DIR`,
`XDG_CACHE_HOME` and `HF_HOME`. sglang reads `SGLANG_CACHE_DIR` rather than
`XDG_CACHE_HOME`, so both are set. `SGLANG_WARMUP_TIMEOUT` defaults to 1800 s:
with a cold cache, eight servers compiling at once overrun sglang's 600 s
default and the run dies after the weights and CUDA graphs are already loaded.

Runs land in `$UNO_EVAL_ROOT/runs/<run>/`. The analysis scripts
(`scoring/scores.py`, `scoring/macro_grid.py`, `scoring/live_tpf.py`, ...) read that root from
`UNO_EVAL_ROOT`, falling back to the current directory.

The jobs carry no `#SBATCH --output=`: `launch.sh` passes an absolute one under
`$UNO_EVAL_ROOT/runs/logs/`. They also carry no account, partition or QoS; pass
those in `CLIENT_SBATCH_ARGS` (client and grading jobs) and `SERVER_SBATCH_ARGS`.

## Engine

The default engine is the one vendored in this repository, `sglang`
(the unified Uno engine). Each setting may name another with
`SGLANG_REPO=...; SG=$SGLANG_REPO`; one that names none gets the vendored tree. Servers run
`PYTHONPATH=$SG/python python -m sglang.launch_server`: the sglang code comes
from that directory, and only the compiled libraries (torch, sgl-kernel) come
from the active Python environment, which must match the pins in
`sglang/python/pyproject.toml` (`sglang-kernel==0.4.9`, `torch==2.14.1`, `flashinfer_python==0.7.1`).

- Each `eval.env` sets `SGLANG_REPO=${SGLANG_REPO:-<vendored sglang>}`, so exporting
  `SGLANG_REPO` before `eval.sh` runs the setting on that engine instead.
- The five `eval.env` files are templates, not records of past runs: `MODEL`
  and `ADAPTER` come from the environment.

## Reporting a result

A result is only reproducible as a triple. Record all three:

    engine   sglang @ <commit>
    eval     uno-plus @ <commit>
    data     data/
