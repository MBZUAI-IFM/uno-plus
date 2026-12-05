# The benchmark suite

Benchmark evaluation of UNO speculative decoding served by SGLang. The engine is an external,
swappable parameter: this repository holds only the client, the benchmark registry and the graders.

## Quick start: the 8-benchmark pull suite

`evaluation/pool_suite.sh` runs **AIME-26, GPQA-Diamond, GSM8K, HumanEval, IFEval, MATH500, MBPP and
MMLU-Pro** (`aime26 gpqa_diamond gsm8k humaneval ifeval math500 mbpp mmlu_pro`) in one shared queue.

    # usage: pool_suite.sh SETTING MODE BLOCK [NODES=1]
    bash evaluation/pool_suite.sh <setting> uno 8 1                            # UNO linear, block 8
    TREE_TOPK=16 TREE_NODES=16 bash evaluation/pool_suite.sh <setting> uno 8 1  # UNO tree 8-16-16
    bash evaluation/pool_suite.sh <setting> ar 8 1                             # AR baseline (BLOCK unused but required)

`<setting>` is any file in `configs/` without `.env`. The run tag is chosen for you:

| mode | tag |
|---|---|
| UNO linear | `pool-<setting>-b<BLOCK>` |
| UNO tree | `pool-<setting>-tree-b<BLOCK>-k<TREE_TOPK>-q<TREE_NODES>` |
| AR | `pool-<setting>` |

What gets submitted (via `evaluation/launch_dep.sh`): one CPU client job first (8 cores, 16 GB, main/arch),
then `NODES` exclusive 8×GPU server nodes that start only once the client runs (`--dependency=after`).
Each node starts `NGPU / TP` servers (default 8 servers at TP 1, 16 concurrent requests each); the client
waits up to 4 h for the first server to register and pulls from every registered server, so nodes can
join a run in flight. Submitting again with the same arguments resumes: finished generations are kept.

Client sampling (`evaluation/slurm/client.sbatch`): temperature 1.0, top-p 0.95, top-k 0, at most 131072
new tokens, context 147456. Stop ids and chat-template kwargs come from the setting
(`CLIENT_STOP_TOKEN_IDS`, `CLIENT_CHAT_TEMPLATE_KWARGS`), defaulting to K2-Horizon's.

Results of a finished (or running) pool run:

    python3 evaluation/scoring/scores.py <setting>-b8        # accuracy and TPF per benchmark; RUN = tag without "pool-"
    python3 evaluation/scoring/macro_grid.py pool-<setting>-b8   # macro accuracy and macro TPF over the 8 benchmarks
    python3 evaluation/scoring/live_tpf.py                       # TPF of runs still in flight

## TPF

Per benchmark, TPF = sum(output tokens) / sum(decoder forwards) over every sequence of that benchmark,
read from the per-sequence stats in `generations.jsonl` (the same definition as the client's
`forward_weighted_mean_sequence_tpf`). The table metric is the unweighted mean of the per-benchmark TPFs
over the 8 benchmarks, including length-truncated sequences. A per-sequence average
(`unweighted_mean_sequence_tpf`) differs by up to 35% and is not the table metric.

## Provenance

Derived from nano-vllm-uno (Apache-2.0, `drproduck/nano-vllm-uno`, branch `uno-evals-rectifier`,
commit `e33fa62`):

- `evaluation/graders/` — benchmark registry, prompt/budget logic and graders, copied with only the
  import prefix changed. Includes a vendored copy of Google's IFEval checker in `eval/ifeval_lib/`.
- `evaluation/suite.py` — suite preparation and result helpers, extracted from nano's
  `pull_suite.py` without its engine and worker code.
- `evaluation/client.py` — the SGLang OpenAI-server client, imports rewired.
- `tests/test_client.py` — nano's test, rewired.

Everything under `slurm/` and `scoring/` and `configs/` is ours. One grading change from nano: MBPP is scored only on
the text after `</think>`, as HumanEval already was.

## Layout

| path | what |
|---|---|
| `evaluation/graders/` | the graders: math_verify, code/LCB execution, IFEval, multiple choice, LLM judge |
| `evaluation/suite.py`, `client.py` | suite preparation and the server client |
| `slurm/` and `scoring/` | launchers, Slurm jobs, grading and the analysis/table scripts |
| `configs/*.env` | one file per evaluated setting: model, adapter, engine repo, server and client flags |
| `tests/` | unit tests (pull runner, official stats, resume, manifest, server discovery) |

## Paths

Nothing is written inside the repository. Two roots, both overridable; `env.sh`
sets them:

| variable | default | what |
|---|---|---|
| `UNO_REPO` | this directory's parent (`eval/`) | the harness itself, for scripts that source or exec each other |
| `UNO_EVAL_ROOT` | `$TMPDIR/uno-eval` | runs, logs and caches — point it at shared storage for real runs, never at `$HOME` |
| `SGLANG_REPO` | `engine/sglang` | the engine whose `python/` goes on `PYTHONPATH` |
| `DATA_ROOT_OVERRIDE` | `evaluation/data/` | benchmark data; read by `slurm/client.sbatch` only |
| `NLTK_DATA` | `$UNO_EVAL_ROOT/nltk_data` | NLTK resources for the IFEval grader |

Four kernel/module caches default into `$UNO_EVAL_ROOT/cache/`, so nothing is
written to anyone's home: `FLASHINFER_WORKSPACE_BASE`, `SGLANG_CACHE_DIR`,
`XDG_CACHE_HOME` and `HF_HOME`. sglang reads `SGLANG_CACHE_DIR` rather than
`XDG_CACHE_HOME`, so both are set. `SGLANG_WARMUP_TIMEOUT` defaults to 1800 s:
with a cold cache, eight servers compiling at once overrun sglang's 600 s
default and the run dies after the weights and CUDA graphs are already loaded.

Runs land in `$UNO_EVAL_ROOT/runs/<tag>/`. The analysis scripts
(`scoring/scores.py`, `scoring/macro_grid.py`, `scoring/live_tpf.py`, ...) read that root from
`UNO_EVAL_ROOT`, falling back to the current directory.

`#SBATCH --output=` lines are relative: Slurm resolves them against the submit
directory, and shell variables are not expanded in `#SBATCH` directives. Submit
from `$UNO_EVAL_ROOT`, or pass `--output=` on the `sbatch` command line.

All Slurm jobs in `slurm/` and `scoring/` run on `--partition=main --qos=arch`.

## Engine

The default engine is the one vendored in this repository, `engine/sglang`
(our `uno-unified` branch at `55098f660a`). Each setting may name another with
`SGLANG_REPO=...; SG=$SGLANG_REPO`; one that names none gets the vendored tree. Servers run
`PYTHONPATH=$SG/python python -m sglang.launch_server`: the sglang code comes
from that directory, and only the compiled libraries (torch, sgl-kernel) come
from the active Python environment.

- A config is sourced after the default is set and assigns `SGLANG_REPO`
  directly, so exporting `SGLANG_REPO` on the command line does not change the
  engine of a setting that names one. To run a setting on another engine, add a
  new config.
- The three configs shipped here are templates, not records of past runs. Copy
  one, rename it, and point `MODEL` and `ADAPTER` at your own export.

## Other launchers

All 14 benchmarks unless `BENCHMARKS` is set (space-separated names):

    # single node, servers and client in one job
    sbatch --exclusive --gres=gpu:8 --mem=0 --cpus-per-task=64 \
      --export=ALL,SETTING=<setting>,MODE=uno,TAG=<name> evaluation/slurm/serve_node.sbatch
    # any number of nodes; servers and client are separate jobs, all submitted at once
    bash evaluation/launch.sh SETTING MODE TAG NODES
    bash evaluation/launch.sh --add SETTING MODE TAG NODES    # more server nodes for a running run

For runs launched one benchmark per job (tags `<prefix>-<benchmark>`):
`python3 evaluation/scoring/summarize.py RUNS_ROOT SETTING` reads only `full-<setting>-{uno,ar}` runs.

## Reporting a result

A result is only reproducible as a triple. Record all three:

    engine   engine/sglang @ <commit>
    eval     Uno-plus-training @ <commit>
    data     data/
