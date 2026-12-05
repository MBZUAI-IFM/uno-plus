#!/usr/bin/env python3
"""Materialise a base-model control checkpoint the native eval can load.

The converted base at `models/xllm/k2mova-36B-a4B` is a *full* (unsharded) DCP
per TP rank and its `config.json` is the forward converter's minimal
`native_config()` -- it has no `slurm` or `tokenizer` block, so
`xllm/reloading.py:69-72` (`cfg["slurm"]["world_size"]`) raises KeyError and
`eval.py` cannot open it.

This writes a thin control directory:
  * `sharded_model.tpNN` -> symlink to the base's `full_model.tpNN`
    (dist_ckpt.load reshards 1-way -> N-way on read, so no 140 GB copy)
  * a `config.json` copied from the trained run with `lora_rank = 0` and
    `lora_sparse_mask_compute = false`, i.e. exactly the base network that the
    LoRA deltas were added to.

That gives a like-for-like accuracy/NFE control: same decode loop, same
prompt, same tasks, adapters off.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True,
                    help="converted base dir with full_model.tpNN")
    ap.add_argument("--from-checkpoint", type=Path, required=True,
                    help="a trained checkpoint whose config.json we clone")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base = args.base_dir.resolve()
    src = args.from_checkpoint.resolve()
    out = args.output_dir.resolve()
    tp_size = int(json.loads((src / "config.json").read_text())["model_parallel_size"])

    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out} exists; pass --overwrite")
        shutil.rmtree(out)
    tmp = out.with_name(f".{out.name}.incomplete-{os.getpid()}")
    tmp.mkdir(parents=True)

    for rank in range(tp_size):
        link = tmp / f"sharded_model.tp{rank:02d}"
        target = base / f"full_model.tp{rank:02d}"
        if not target.is_dir():
            raise FileNotFoundError(target)
        link.symlink_to(target)
        print(f"LINK {link} -> {target}")

    cfg = json.loads((src / "config.json").read_text())
    cfg["model"]["lora_rank"] = 0
    cfg["model"]["lora_alpha"] = 0.0
    cfg["model"]["lora_freeze_base"] = False
    cfg["model"]["lora_sparse_mask_compute"] = False
    cfg["eval_control"] = {
        "is_base_control": True,
        "weights_from": str(base),
        "config_from": str(src),
        "note": ("LoRA disabled; sharded_model.tpNN are symlinks to the "
                 "converted base full_model.tpNN. dist_ckpt reshards on read."),
    }
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    (tmp / "READY").write_text("CONTROL\n")
    shutil.move(str(tmp), str(out))
    print(f"CONTROL_READY output={out} tp={tp_size} lora_rank=0")
    print(f"CONTROL_MANIFEST {json.dumps(cfg['eval_control'], sort_keys=True)}")


if __name__ == "__main__":
    main()