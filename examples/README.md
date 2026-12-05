# Examples

One folder per K2-Horizon model. Every folder holds the same three scripts, so
the commands only differ in the path:

| | |
| --- | --- |
| `train.sh` | the full training recipe for that model, as a Slurm batch script |
| `serve.sh` | start [`engine/sglang`](../engine) on an exported base + adapter, with that model's server flags |
| `eval.sh` | run the eight-benchmark accuracy suite against that server |

| folder | base | train | eval config |
| --- | --- | --- | --- |
| [`k2h-0.9b/`](k2h-0.9b) | K2-Horizon 0.9B, dense, static YaRN | 4 nodes | [`k2h09b.env`](../evaluation/configs/k2h09b.env) |
| [`k2h-3.7b/`](k2h-3.7b) | K2-Horizon 3.7B, dense | 8 nodes | [`k2h37b.env`](../evaluation/configs/k2h37b.env) |
| [`k2h-7b/`](k2h-7b) | K2-Horizon 7B, dense | 16 nodes | [`k2h7b.env`](../evaluation/configs/k2h7b.env) |
| [`mova-36b/`](mova-36b) | MoVA 36B-A4B, 100 routed FFN + 64 value experts | 16 nodes, 3 variants | [`mova36b.env`](../evaluation/configs/mova36b.env) |
| [`k2h-375b/`](k2h-375b) | K2-Horizon 375B-A23B, 192 routed FFN experts | 16 nodes | [`k2h375b.env`](../evaluation/configs/k2h375b.env) |

Every model trains on the same objective with the same block-size curriculum
(2 → 4 → 8); what differs is the base, the node count and, for the MoE bases,
which modules the adapter covers.

## The three steps

```shell
# 1. Train. Site routing is left unset on purpose; add it at submit time.
sbatch --account=<acct> --partition=<part> examples/k2h-7b/train.sh

# 2. Export the DCP checkpoint to HuggingFace format, then serve it.
#    See "Export & conversion" in the top-level README; the engine cannot
#    read DCP checkpoints.
MODEL=<exported base> ADAPTER=<exported adapter> bash examples/k2h-7b/serve.sh
python3 inference/generate.py --prompt "Write a haiku about GPUs." --chat

# 3. Evaluate. UNO_EVAL_ROOT holds runs, logs and caches, and must not be $HOME.
export UNO_EVAL_ROOT=/shared/scratch/uno-eval
MODEL=<exported base> ADAPTER=<exported adapter> bash examples/k2h-7b/eval.sh uno 8 1
python3 evaluation/scoring/scores.py k2h7b-b8
```

`eval.sh` takes `[uno|ar] [BLOCK] [NODES]` and defaults to `uno 8 1`. Run the
`ar` arm too: it answers the same questions through plain autoregressive
decoding, which is what the UNO numbers are compared against.

Both scripts can be checked without taking a GPU: `SERVE_PRINT_ONLY=1` prints
the server command, `UNO_DRY_RUN=1` prints the `sbatch` lines.

## Changing a recipe

[`docs/training_launchers.md`](../docs/training_launchers.md) has the per-model
command lines, the single-span and benchmark modes, and the `--model.*` /
`--blockdiff.*` flags that shape acceptance length and draft cost.
[`docs/mova_reproduce.md`](../docs/mova_reproduce.md) covers multi-node resume.

## Adding a model

Copy the folder of the closest model, then change three things: the preset and
`--model.*` flags in `train.sh`, the extra server flags in `serve.sh`, and the
setting name in `eval.sh` — which is the basename of a new
`evaluation/configs/<name>.env`.
