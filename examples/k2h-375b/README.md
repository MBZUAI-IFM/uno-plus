# K2-Horizon-375B-A23B

| | |
| --- | --- |
| preset | `k2moe-375B-a23B` |
| base | K2-Horizon 375B-A23B, 192 routed FFN experts |
| nodes | 16 |
| curriculum | block 2 → 4 → 8 |
| eval config | [`evaluation/configs/k2h375b.env`](../../evaluation/configs/k2h375b.env) |

## Files

| | |
| --- | --- |
| `train.sh` | 16 nodes, multi-span block-diffusion LoRA on input-aligned Arrow shards (same recipe as `mova-36b`) |
| `serve.sh` | start the UNO engine on an exported base + adapter |
| `eval.sh` | run the 8-benchmark pull suite against that server |

## Train

```shell
sbatch examples/k2h-375b/train.sh
```

Set the base-model, tokenizer, data and save directories as environment
variables before submitting; the launcher lists them in its header. Add
`--partition` / `--account` / `--qos` at `sbatch` time if your cluster needs
them — the launchers leave site routing unset.

## Serve

```shell

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/k2h-375b/serve.sh

python3 inference/generate.py --prompt "Write a haiku about GPUs." --chat
```

`BLOCK` sets the linear draft length (default 8); `TREE_TOPK` with
`TREE_NODES` switches to the tree draft. `SERVE_PRINT_ONLY=1` prints the server
command without taking a GPU.

## Evaluate

```shell
export UNO_EVAL_ROOT=/shared/scratch/uno-eval   # runs, logs and caches; never $HOME

MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/k2h-375b/eval.sh uno 8 1    # 1 server node, linear draft, block 8
MODEL=<exported base> ADAPTER=<exported adapter> \
  bash examples/k2h-375b/eval.sh ar  8 1    # the AR baseline on the same questions

python3 evaluation/scoring/scores.py k2h375b-b8
```

`UNO_DRY_RUN=1` prints the `sbatch` lines instead of submitting them. The suite
itself is described in [evaluation/README.md](../../evaluation/README.md).

Export the base and the adapter first — see
[Export & conversion](../../README.md#export--conversion). The engine cannot
read DCP checkpoints.
