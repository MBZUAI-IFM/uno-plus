#!/usr/bin/env python3
"""Self-test for the exporter's checkpoint-shape detection and its guards.

`export_mova_dcp_to_hf.py` has no unit tests; its `--only-verify` mode
is the end-to-end check and needs a real (multi-GB) DCP.  This covers the logic
that decides *which* path to take and the four failure modes that must not be
silent, all on synthetic objects, so it runs in a second and needs no
checkpoint, except where noted:

  1. a checkpoint with base + LoRA  -> `base_and_lora`, base read from the run
  2. a checkpoint with only `.lora_` -> `lora_only`, base read from
     `--base_model_dir`
  3. a half-written adapter (A without B) must raise, not export un-merged
  4. an adapter in the checkpoint that the converter never merged must raise
  5. a `--base_model_dir` that is not this model must raise -- needs a real
     model-only checkpoint in `MOVA_BASE_MODEL_DIR`, skipped without one
  6. a `--base_model_dir` that is a training checkpoint (holds LoRA) must raise
  7. `.lora_dropout`-style keys are reported, not silently dropped
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import export_mova_dcp_to_hf as ex  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}{' ' + detail if detail else ''}",
          flush=True)
    if not cond:
        FAILURES.append(name)


def skip(name: str, why: str) -> None:
    print(f"SKIP {name} ({why})", flush=True)


def raises(name: str, exc: type[BaseException], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc as e:
        print(f"PASS {name} raised {type(e).__name__}: {str(e)[:110]}", flush=True)
        return
    except BaseException as e:  # noqa: BLE001
        check(name, False, f"raised {type(e).__name__} instead of {exc.__name__}: {e}")
        return
    check(name, False, "did not raise")


class FakeReader:
    """Just enough of `DcpReader` for the classification and LoRA-key logic."""

    def __init__(self, keys: dict[str, list[int]]):
        self.ckpt = Path("/fake")
        self.paths = [Path(f"/fake/sharded_model.tp{i:02d}") for i in range(2)]
        self.meta = [dict(keys), dict(keys)]
        self.key_sets_agree = True
        self.loaded: dict[str, torch.Tensor] = {}

    def load(self, keys):
        out = {}
        for k in keys:
            if k not in self.loaded:
                raise KeyError(f"not staged: {k}")
            out[k] = [self.loaded[k], self.loaded[k]]
        return out

    def size(self, key, rank=0):
        return list(self.loaded[key].shape)

    def keys(self, prefix):
        return sorted(k for k in self.meta[0] if k.startswith(prefix))

    def classify(self):
        return ex.DcpReader.classify(self)


BASE_KEYS = {
    "layers.0.norm.weight": [1280],
    "layers.0.attention.wq.base_layer.weight": [2048, 2560],
    "embed.weight": [250624, 1280],
}
LORA_KEYS = {
    "layers.0.attention.wq.lora_a": [64, 2560],
    "layers.0.attention.wq.lora_b": [2048, 64],
}


def main() -> None:
    # 1. base + LoRA
    full = FakeReader({**BASE_KEYS, **LORA_KEYS})
    kind, info = ex.classify_checkpoint(full)
    check("classify_full_is_base_and_lora", kind == "base_and_lora", kind)
    check("classify_full_counts",
          info["n_base_keys"] == 3 and info["n_lora_a"] == 1
          and info["n_lora_b"] == 1 and info["n_lora_other"] == 0,
          json.dumps({k: info[k] for k in
                      ("n_base_keys", "n_lora_a", "n_lora_b", "n_lora_other")}))

    # 2. LoRA only
    lo = FakeReader(dict(LORA_KEYS))
    kind, info = ex.classify_checkpoint(lo)
    check("classify_lora_only", kind == "lora_only", kind)
    check("classify_lora_only_counts",
          info["n_base_keys"] == 0 and info["n_lora_keys"] == 2)

    # 3. half-written adapter
    half = FakeReader({"layers.0.attention.wq.lora_a": [64, 2560]})
    raises("half_adapter_raises", KeyError, ex.lora_keys, half,
           "layers.0.attention.wq.base_layer.weight")

    # 4. adapter present but never merged
    inputs = ex.Inputs(FakeReader(dict(LORA_KEYS)), lo, Path("/base"), False)
    raises("unmerged_adapter_raises", ValueError, inputs.record_layer_lora,
           "layers.0.", {"layers.0.attention.wq.lora_a"})

    # ... and the same call succeeds when everything was consumed
    ok = ex.Inputs(FakeReader(dict(LORA_KEYS)), lo, Path("/base"), False)
    ok.record_layer_lora("layers.0.", set(LORA_KEYS))
    check("consumed_adapter_ok", ok.consumed_lora == set(LORA_KEYS))

    # 5. wrong base model. These two clone a real model-only config to mutate,
    #    so they are the only checks here that need a checkpoint on disk:
    #    MOVA_BASE_MODEL_DIR names it, and DEFAULT_BASE_MODEL_DIR is "" when it
    #    is unset, which reads ./config.json. They are skipped rather than
    #    allowed to abort the self-test, so everything below still runs.
    real = Path(ex.DEFAULT_BASE_MODEL_DIR)
    if ex.DEFAULT_BASE_MODEL_DIR and (real / "config.json").is_file():
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_cfg = json.loads((real / "config.json").read_text())

            mismatched = root / "wrong_model"
            mismatched.mkdir()
            (mismatched / "READY").write_text("COMPLETE\n")
            bad = json.loads(json.dumps(base_cfg))
            bad["model"]["num_layers"] = 32
            (mismatched / "config.json").write_text(json.dumps(bad))
            run_cfg = json.loads((real / "config.json").read_text())
            raises("base_model_shape_mismatch_raises", ValueError,
                   ex.assert_same_model, run_cfg, mismatched)

            # ... and a missing READY is caught too
            incomplete = root / "incomplete"
            incomplete.mkdir()
            (incomplete / "config.json").write_text(json.dumps(base_cfg))
            raises("base_model_without_ready_raises", FileNotFoundError,
                   ex.assert_same_model, run_cfg, incomplete)
    else:
        why = "set MOVA_BASE_MODEL_DIR to a model-only checkpoint"
        skip("base_model_shape_mismatch_raises", why)
        skip("base_model_without_ready_raises", why)

    # 6. --base_model_dir pointing at a training checkpoint
    raises("base_model_with_lora_raises", ValueError,
           ex.assert_model_only, FakeReader(dict(LORA_KEYS)))

    # 7. non-A/B LoRA keys are reported, not silently dropped
    drop = FakeReader({**LORA_KEYS,
                       "layers.0.attention.wq.lora_dropout.weight": [64]})
    inputs = ex.Inputs(drop, lo, Path("/base"), False)
    inputs.record_layer_lora("layers.0.", set(LORA_KEYS))
    check("lora_dropout_reported",
          list(inputs.ignored_lora) == ["layers.0.attention.wq.lora_dropout.weight"],
          json.dumps(inputs.ignored_lora))
    check("lora_dropout_not_counted_as_merged",
          inputs.consumed_lora == set(LORA_KEYS))

    # 8. the merge itself, on synthetic tensors, against the documented formula.
    #    LoRA shards the *rank* across TP, so each rank holds rank/tp of it.
    r = FakeReader(dict(LORA_KEYS))
    a = torch.randn(1, 2560)
    b = torch.randn(2048, 1)
    r.loaded["layers.0.attention.wq.lora_a"] = a
    r.loaded["layers.0.attention.wq.lora_b"] = b
    delta, sides = ex.lora_delta_2d(r, "layers.0.attention.wq.base_layer.weight",
                                    2, 16.0, set())
    expect = (torch.cat([b, b], dim=1) @ torch.cat([a, a], dim=0)) * 16.0
    check("delta_equals_alpha_over_rank_BA",
          torch.equal(delta, expect) and sides[0].shape == (2, 2560)
          and sides[1].shape == (2048, 2))

    # 9. permute_qk really is the inverse of unpermute_qk (the known trap)
    from xllm.bridges.mova.convert_hf_mova_to_xllm import unpermute_qk  # noqa: PLC0415
    x = torch.randn(32 * 8, 2560)          # heads=8, rows = 8 * (rows/heads/2)
    r8, c8 = x.shape
    check("permute_qk_inverts_unpermute_qk",
          torch.equal(ex.permute_qk(unpermute_qk(x, 8), 8, r8, c8), x))
    check("unpermute_qk_not_an_involution",
          not torch.equal(unpermute_qk(unpermute_qk(x, 8), 8), x))

    print(f"\nSELFTEST {'PASS' if not FAILURES else 'FAIL'} "
          f"n_failures={len(FAILURES)} {FAILURES}", flush=True)
    raise SystemExit(1 if FAILURES else 0)


def _check_base_dir_has_no_lora(reader) -> None:
    if reader.classify()["n_lora_keys"]:
        raise ValueError("--base_model_dir must be the model-only checkpoint")
    return None


if __name__ == "__main__":
    main()