# K2-Horizon-MoVA-36B-A4B

| | |
| --- | --- |
| preset | `k2mova-36B-a4B` |
| base | MoVA 36B-A4B, 100 routed FFN experts + 64 value experts |
| nodes | 16 |
| curriculum | block 2 → 4 → 8 |
| eval config | [`evaluation/configs/mova36b.env`](../../evaluation/configs/mova36b.env) |

## Files

| | |
| --- | --- |
| `train.sh` | 16 nodes, multi-span, on input-aligned OpenThoughts Arrow shards |
| `train_singlespan.sh` | 8 nodes, one span per sequence |
| `train_router_kl.sh` | submits `train.sh` with the router-KL term on |
| `train_16node.sbatch` | the production wrapper: sources `scripts/env.sh`, resumes, runs `train.sh` — see [docs/mova_reproduce.md](../../docs/mova_reproduce.md) |
| `serve.sh` | start the UNO engine on an exported base + adapter |
| `eval.sh` | run the 8-benchmark pull suite against that server |

## Train

```shell
sbatch examples/mova-36b/train.sh              # multispan
sbatch examples/mova-36b/train_singlespan.sh   # single span
bash   examples/mova-36b/train_router_kl.sh    # with router-KL
sbatch examples/mova-36b/train_16node.sbatch   # the production wrapper
```

Set the base-model, tokenizer, data and save directories as environment
variables before submitting; the launcher lists them in its header. Add
`--partition` / `--account` / `--qos` at `sbatch` time if your cluster needs
them — the launchers leave site routing unset.

## Serve

```shell

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/mova-36b/serve.sh

python3 inference/generate.py --prompt "Write a haiku about GPUs." --chat
```

`BLOCK` sets the linear draft length (default 8); `TREE_TOPK` with
`TREE_NODES` switches to the tree draft. `SERVE_PRINT_ONLY=1` prints the server
command without taking a GPU.

## Evaluate

```shell
export UNO_EVAL_ROOT=/shared/scratch/uno-eval   # runs, logs and caches; never $HOME

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/mova-36b/eval.sh uno 8 1    # 1 server node, linear draft, block 8
MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/mova-36b/eval.sh ar  8 1    # the AR baseline on the same questions

python3 evaluation/scoring/scores.py mova36b-b8
```

`UNO_DRY_RUN=1` prints the `sbatch` lines instead of submitting them. The suite
itself is described in [evaluation/README.md](../../evaluation/README.md).

Export the base and the adapter first — see
[Export & conversion](../../README.md#export--conversion). The engine cannot
read DCP checkpoints.
