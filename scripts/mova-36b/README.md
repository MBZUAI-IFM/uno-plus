# K2-Horizon-MoVA-36B-A4B

| | |
| --- | --- |
| preset | `k2mova-36B-a4B` |
| base | MoVA 36B-A4B, 100 routed FFN experts + 64 value experts |
| nodes | 16 |
| curriculum | block 2 → 4 → 8 |
| eval config | [`eval.env`](eval.env) |

## Files

| | |
| --- | --- |
| `train.sh` | 16 nodes, multi-span, on input-aligned OpenThoughts Arrow shards |
| `train_router_kl.sh` | submits `train.sh` with the router-KL term on |
| `train_16node.sbatch` | the production wrapper: sources `scripts/env.sh`, resumes, runs `train.sh` — see [docs/mova_reproduce.md](../../docs/mova_reproduce.md) |
| `serve.sh` | start the UNO engine on an exported base + adapter |
| `eval.sh` | run the 8-benchmark accuracy suite against that server |
| `eval.env` | the server and client settings `eval.sh` uses |

## Train

```shell
sbatch scripts/mova-36b/train.sh              # multispan
bash   scripts/mova-36b/train_router_kl.sh    # with router-KL
sbatch scripts/mova-36b/train_16node.sbatch   # the production wrapper
```

For `train.sh` and `train_router_kl.sh`, set `MOVA_BASE_MODEL_DIR`,
`MOVA_TOKENIZER_DIR`, `MOVA_DATA_DIR` and `MOVA_SAVE_DIR` before submitting, and
add `--partition` / `--account` / `--qos` at `sbatch` time if your cluster needs
them — those launchers leave site routing unset. `train_16node.sbatch` is
different: it reads its directories from fixed locations under
`H=${PROD_HOME:-$HOME}` (save dir overridable with `PROD_DIR`) and carries our
cluster's partition, account and QoS, which you override on the `sbatch` command
line. See [docs/mova_reproduce.md](../../docs/mova_reproduce.md).

## Serve

```shell

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash scripts/mova-36b/serve.sh

python3 generate.py --prompt "Write a haiku about GPUs." --chat
```

`BLOCK` sets the linear draft length (default 8); `TREE_TOPK` with
`TREE_NODES` switches to the tree draft. `SERVE_PRINT_ONLY=1` prints the server
command without taking a GPU.

## Evaluate

```shell
export UNO_EVAL_ROOT=/shared/scratch/uno-eval   # runs, logs and caches; never $HOME

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash scripts/mova-36b/eval.sh uno 8 1    # 1 server node, linear draft, block 8
MODEL=<exported base> ADAPTER=<exported adapter> \
  bash scripts/mova-36b/eval.sh ar  8 1    # the AR baseline on the same questions

python3 evaluation/scoring/scores.py mova36b-b8
```

The run is graded automatically when generation finishes. `eval.sh add ...`
adds server nodes to a running run, `eval.sh grade mova36b-b8` re-grades it on a CPU
node, and `UNO_DRY_RUN=1` prints the `sbatch` lines instead of submitting them.
The suite itself is described in [evaluation/README.md](../../evaluation/README.md).

Export the base and the adapter first — see
[Export & conversion](../../README.md#export--conversion). The engine cannot
read DCP checkpoints.
