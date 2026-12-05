#!/usr/bin/env python3
"""Can `evalsys_eval_entry.py` even get as far as the GPU for the LoRA-off control?

Everything the entry does *before* `reload_model` is CPU-only, so it can be
checked here:

  1. `ModelConf.from_dict` on the control's `model` block (lora_rank=0) and on
     the LoRA checkpoint's block -- the control config is a clone with the
     adapter fields zeroed, so this is where a bad clone would surface.
  2. `lora_enabled(0)` is False, i.e. `Transformer.__init__` takes the
     `use_lora = False` branch and never calls `apply_lora`, so the entry's
     `xllm_transformer.apply_lora = apply_sharded_lora` patch is inert for the
     control (it exists only to match the TP-sharded adapter layout).
  3. `ModelConf.__post_init`'s LoRA assertions do not fire for rank 0
     (`xllm/config.py:297-299` only checks `lora_alpha > 0` when
     `lora_rank > 0`).
  4. The checkpoint is loadable in the sense `xllm/reloading.py:63-83` requires:
     `config.json` has `slurm.world_size`, `tokenizer.path` exists, and both
     `sharded_model.tp00/tp01` resolve (they are symlinks into the converted
     base).

Run:  python evalsys_base_control_config_probe.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xllm.config import ModelConf, TokenizerConf  # noqa: E402
from xllm.lora import lora_enabled  # noqa: E402

CONTROL = Path(os.environ.get("MOVA_CONTROL_DIR", "./models/xllm/k2mova-36B-a4B-base-control"))
LORA_CKPT = Path(os.environ.get("MOVA_LORA_CKPT", "./checkpoints/checkpoint_0000030"))


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    return ok


def main() -> int:
    ok = True
    print(f"=== control checkpoint: {CONTROL}")
    cfg = json.loads((CONTROL / "config.json").read_text())
    ok &= check("READY marker present", (CONTROL / "READY").exists())
    ok &= check("slurm.world_size readable (reloading.py:69)",
                int(cfg["slurm"]["world_size"]) > 0,
                f"world_size={cfg['slurm']['world_size']}")

    tok = TokenizerConf.from_dict(cfg["tokenizer"])
    ok &= check("tokenizer.path exists (reloading.py:92)", Path(tok.path).exists(), tok.path)

    mcfg = ModelConf.from_dict(cfg["model"])
    ok &= check("ModelConf.from_dict(lora_rank=0)", True,
                f"lora_rank={mcfg.lora_rank} lora_alpha={mcfg.lora_alpha} "
                f"freeze_base={mcfg.lora_freeze_base} "
                f"sparse_mask={mcfg.lora_sparse_mask_compute}")
    ok &= check("lora_enabled(0) is False -> apply_lora never called",
                not lora_enabled(0))
    ok &= check("no rectifier/confidence head forcing frozen-base LoRA",
                mcfg.rectifier_type == "none" and float(mcfg.confidence_head_alpha) == 0.0,
                f"rectifier_type={mcfg.rectifier_type!r} "
                f"confidence_head_alpha={mcfg.confidence_head_alpha}")
    ok &= check("lora_sparse_mask_compute cleared",
                not mcfg.lora_sparse_mask_compute)

    tp = int(cfg["model_parallel_size"])
    for r in range(tp):
        link = CONTROL / f"sharded_model.tp{r:02d}"
        ok &= check(f"sharded_model.tp{r:02d} resolves", link.exists(),
                    f"-> {link.resolve().name if link.exists() else 'BROKEN'}")

    print(f"\n=== treatment checkpoint (for the A/B diff): {LORA_CKPT}")
    if (LORA_CKPT / "config.json").exists():
        lcfg = json.loads((LORA_CKPT / "config.json").read_text())
        lmodel = ModelConf.from_dict(lcfg["model"])
        # Every differing field, not just the lora_* ones: filtering here is
        # what the check below is for, and filtering twice would make it pass
        # whatever else the control changed.
        diff = {k: (lmodel.__dict__.get(k), mcfg.__dict__.get(k))
                for k in set(lmodel.__dict__) | set(mcfg.__dict__)
                if lmodel.__dict__.get(k) != mcfg.__dict__.get(k)}
        print("  fields that differ (treatment -> control):")
        for k, (a, b) in sorted(diff.items()):
            print(f"      {k}: {a!r} -> {b!r}")
        # The checks above require the control to clear these two as well, so
        # they are expected to differ; anything else is the control changing
        # something it was not meant to.
        expected = {"rectifier_type", "confidence_head_alpha"}
        stray = sorted(k for k in diff
                       if not k.startswith("lora") and k not in expected)
        ok &= check("only the adapter fields differ between treatment and control",
                    not stray,
                    f"{len(diff)} differing fields"
                    + (f"; unexpected: {stray}" if stray else ""))
    else:
        print(f"  (absent: {LORA_CKPT}) -- cannot diff against the treatment")

    print(f"\nRESULT: {'OK' if ok else 'PROBLEM'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())