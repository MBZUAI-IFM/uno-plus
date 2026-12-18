# Scripts

Every launcher in the repository lives here. Shared by all models:

| | |
| --- | --- |
| [`env.sh`](env.sh) | training environment setup; `source scripts/env.sh` before launching |
| [`build_env.sbatch`](build_env.sbatch) | builds that environment from scratch |
| [`serve.sh`](serve.sh) | starts [`sglang`](../sglang) on an exported base + adapter; the per-model `serve.sh` calls it with that model's flags |
| [`eval/`](eval) | the accuracy-suite jobs behind every `eval.sh`: `launch.sh` submits them, `client.sbatch` dispatches the questions and grades, `serve_node.sbatch` + `lib_servers.sh` run the servers, `grade.sh` / `grade.sbatch` grade |
| [`export/`](export) | `export_mova.sbatch`: MoVA DCP → HuggingFace export on a CPU node |

The rest is one folder per K2-Horizon model. Every folder holds the same four
files, so the commands only differ in the path:

| | |
| --- | --- |
| `train.sh` | the full training recipe for that model, as a Slurm batch script |
| `serve.sh` | start [`sglang`](../sglang) on an exported base + adapter, with that model's server flags |
| `eval.sh` | run the benchmark suite against that server (12 benchmarks for the dense K2-Horizon models, 8 for MoVA and 375B) |
| `eval.env` | the server and client settings `eval.sh` uses |

| folder | base | train | eval config |
| --- | --- | --- | --- |
| [`k2h-0.9b/`](k2h-0.9b) | K2-Horizon 0.9B, dense, static YaRN | 4 nodes | [`k2h-0.9b/eval.env`](k2h-0.9b/eval.env) |
| [`k2h-3.7b/`](k2h-3.7b) | K2-Horizon 3.7B, dense | 8 nodes | [`k2h-3.7b/eval.env`](k2h-3.7b/eval.env) |
| [`k2h-7b/`](k2h-7b) | K2-Horizon 7B, dense | 8 nodes | [`k2h-7b/eval.env`](k2h-7b/eval.env) |
| [`mova-36b/`](mova-36b) | MoVA 36B-A4B, 100 routed FFN + 64 value experts | 16 nodes, 3 variants | [`mova-36b/eval.env`](mova-36b/eval.env) |
| [`k2h-375b/`](k2h-375b) | K2-Horizon 375B-A23B, 192 routed FFN experts | 16 nodes | [`k2h-375b/eval.env`](k2h-375b/eval.env) |

The dense K2-Horizon models train at a fixed block size of 8 with a position-weighted loss; the MoVA and
375B recipes use the 2 → 4 → 8 block-size curriculum. What else differs is the base, the node count and, for
the MoE bases, which modules the adapter covers.

## The three steps

```shell
# 1. Train. Site routing is left unset on purpose; add it at submit time.
sbatch --account=<acct> --partition=<part> scripts/k2h-7b/train.sh

# 2. Export the DCP checkpoint to HuggingFace format, then serve it.
#    See "Export & conversion" in the top-level README; the engine cannot
#    read DCP checkpoints.
MODEL=<exported base> ADAPTER=<exported adapter> bash scripts/k2h-7b/serve.sh
python3 generate.py --prompt "Write a haiku about GPUs." --chat

# 3. Evaluate. UNO_EVAL_ROOT holds runs, logs and caches, and must not be $HOME.
export UNO_EVAL_ROOT=/shared/scratch/uno-eval
MODEL=<exported base> ADAPTER=<exported adapter> bash scripts/k2h-7b/eval.sh uno 8 1
python3 evaluation/scoring/scores.py k2h7b-b8
```

`eval.sh` takes `[uno|ar] [BLOCK] [NODES]` and defaults to `uno 8 1`. Run the
`ar` arm too: it answers the same questions through plain autoregressive
decoding, which is what the UNO numbers are compared against. The run is graded
automatically when generation finishes; `eval.sh add ...` adds server nodes to a
running run and `eval.sh grade <run> [--partial]` re-grades one on a CPU node.
Cluster routing for those jobs goes in `CLIENT_SBATCH_ARGS` / `SERVER_SBATCH_ARGS`.

Both scripts can be checked without taking a GPU: `SERVE_PRINT_ONLY=1` prints
the server command, `UNO_DRY_RUN=1` prints the `sbatch` lines.

## Changing a recipe

[`docs/training_launchers.md`](../docs/training_launchers.md) has the per-model
command lines and the `--model.*` /
`--blockdiff.*` flags that shape acceptance length and draft cost.
[`docs/mova_reproduce.md`](../docs/mova_reproduce.md) covers multi-node resume.

## Adding a model

Copy the folder of the closest model, then change four things: the preset and
`--model.*` flags in `train.sh`, the extra server flags in `serve.sh` and
`eval.env`, and the setting name on the last line of `eval.sh`, which names the
runs.
