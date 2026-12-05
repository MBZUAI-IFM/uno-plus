#!/usr/bin/env python3
"""Dump the DCP `.metadata` (shapes + chunk layout) of a sharded MoVA checkpoint.

Cheap: reads only the 3.5 MB `.metadata` pickle, never a `.distcp` tensor file.
Run on a CPU-only Slurm node (never on the shared interactive allocation).

Prints, for one TP rank:
  * every key with its global size, dtype, and number of stored chunks
  * per-key min chunk size (to see how FSDP split it)
  * a compact "one layer" listing for a dense and a sparse layer
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_ckpt
from torch.distributed.checkpoint import FileSystemReader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--tp", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dense-layer", type=int, default=0)
    ap.add_argument("--sparse-layer", type=int, default=3)
    args = ap.parse_args()

    model_dir = args.checkpoint_dir / f"sharded_model.tp{args.tp:02d}"
    meta = FileSystemReader(str(model_dir)).read_metadata()
    sdm = meta.state_dict_metadata

    keys = sorted(sdm)
    rows = []
    for key in keys:
        md = sdm[key]
        props = md.properties
        sizes = [int(s) for s in md.size]
        chunks = md.chunks
        # ChunkStorageMetadata exposes .offsets / .sizes as attributes, not __getitem__.
        if chunks and hasattr(chunks[0], 'sizes'):
            min_chunk = [min(int(c.sizes[k]) for c in chunks) for k in range(len(sizes))]
        elif chunks and hasattr(chunks[0], 'chunk'):
            flat = [c.chunk for c in chunks]
            min_chunk = list(flat[0]) if flat else list(sizes)
        else:
            min_chunk = list(sizes)
        rows.append(
            {
                "key": key,
                "size": sizes,
                "dtype": str(props.dtype).replace("torch.", ""),
                "n_chunks": len(chunks),
                "min_chunk": min_chunk,
            }
        )

    by_kind = defaultdict(int)
    for row in rows:
        head = row["key"].split(".")[0]
        by_kind[head] += 1

    report = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "model_dir": str(model_dir),
        "tp": args.tp,
        "n_keys": len(rows),
        "keys_by_top_prefix": dict(sorted(by_kind.items())),
        "n_distcp_files": len(list(model_dir.glob("*.distcp"))),
        "lora_keys": [r for r in rows if ".lora_" in r["key"]],
        "dense_layer": [
            r for r in rows if r["key"].startswith(f"layers.{args.dense_layer}.")
        ],
        "sparse_layer": [
            r for r in rows if r["key"].startswith(f"layers.{args.sparse_layer}.")
        ],
        "globals": [r for r in rows if not r["key"].startswith("layers.")],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"META_KEYS n={len(rows)} lora={len(report['lora_keys'])} "
          f"distcp_files={report['n_distcp_files']}")
    print(f"META_PREFIX {json.dumps(report['keys_by_top_prefix'], sort_keys=True)}")
    for row in report["lora_keys"]:
        print(f"META_LORA {row['key']} size={row['size']} "
              f"min_chunk={row['min_chunk']} n_chunks={row['n_chunks']}")
    print("--- globals ---")
    for row in report["globals"]:
        print(f"META_GLOBAL {row['key']} size={row['size']} dtype={row['dtype']} "
              f"min_chunk={row['min_chunk']}")
    print(f"META_WROTE {args.out}")


if __name__ == "__main__":
    main()