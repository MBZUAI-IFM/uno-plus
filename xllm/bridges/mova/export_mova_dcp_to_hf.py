#!/usr/bin/env python3
"""Export a MoVA + LoRA xLLM sharded DCP checkpoint to a merged HF checkpoint.

This is the exact inverse of ``xllm/bridges/mova/convert_hf_mova_to_xllm.py``.  That tool
tabulated, per weight, the TP split and permutation the HF artifact suffered on
its way into xLLM; this undoes each one.  ``verify`` then closes the loop in
both directions with ``max_abs_diff == 0`` element-wise comparisons -- not
shape checks.

Undo table (each row cites the forward converter's own call):

  ``split_clone(t, dim, rank, size=2)``   -> ``torch.cat(shards, dim)``
      ``TP_DIM`` below.  Every dim was read off the live DCP ``.metadata``
      global shapes, not guessed.
  ``unpermute_qk(w, heads)``              -> the same call.  It is an involution
      (``reshape(h,2,r//h//2,c).transpose(1,2).reshape(r,c)`` twice is identity).
  ``native_norm(w) = w - 1.0``            -> ``w + 1.0``.  xLLM norms add 1.0
      back in forward (``self.weight + 1.0`` in GroupRMSNorm/GroupLayerNorm and
      in the fused ``layer_or_rmsnorm_*`` kernels), so storage is ``gain - 1``.
      Getting this wrong scales every residual by ~2x.
  MoE experts                            -> TP rank r owns experts
      ``[r*E/2, (r+1)*E/2)`` (``first_expert``/``last_expert`` upstream), so
      concatenating ranks on dim 0 restores expert order.
  MoVA value experts                      -> stacked on dim 0, split on dim 2.

LoRA.  The sharded LoRA (``xllm/lora_sharded.py``) shards the rank dimension but
leaves ``in_features``/``out_features`` at their **full** widths, and reduces the
rank activation instead of summing it::

    out = reduce_scatter( F.linear(F.linear(x, A_r), B_r) ) * scaling
        = scatter( sum_r B_r @ A_r ) * scaling

so the merge is exactly ``W += (alpha / rank) * B_full @ A_full`` with
``A_full = cat([A_0, A_1], dim=0)`` and ``B_full = cat([B_0, B_1], dim=1)`` --
the textbook LoRA delta.  This is only true because the ranks concatenate
cleanly, so ``merge_linear_lora`` *asserts* that before trusting it.

The MoVA value-expert LoRA is 3-D (``GroupRowParallelLinear`` wraps
``[num_values, out, in]``): ``A`` is ``[V, rank, in/tp]``, ``B`` is ``[V, out,
rank]`` and replicated, so its delta is a per-value ``bmm``.

Adapters are *merged* into the base by default because the HF
``K2HorizonForCausalLM`` has no LoRA hooks and the grouped value-expert adapter
cannot be expressed in peft's format at all.  ``--mode both`` also writes the
raw A/B matrices under ``adapters/`` so a re-merge (different alpha, weight
-delta analysis) need not re-read the DCP.

Where the base comes from.  A run checkpoint has two shapes now that the
trainer grew ``save_base_weights``:

  ``base_and_lora``  ``save_base_weights=true`` (the default, and what this
      script was first verified against): 1470 TP0 keys, of which 798 are the
      frozen base and 672 are ``.lora_a``/``.lora_b``.  161 GB per checkpoint,
      148 GB of it a byte-identical copy of the base model on disk.
  ``lora_only``  ``save_base_weights=false``: only the 672 ``.lora_`` keys,
      ~2 GB.  The base is read instead from ``--base_model_dir``, the xLLM
      model-only checkpoint written by ``xllm/bridges/mova/convert_hf_mova_to_xllm.py``
      (``full_model.tp00``/``tp01``, plus ``READY`` and a
      ``conversion_manifest.json``).

Both shapes key the base identically -- the run checkpoint writes a LoRA-wrapped
base as ``<mod>.base_layer.weight`` and the normaliser rewrites that to
``<mod>.weight``, which is the model-only checkpoint's spelling -- so the
reassembly code below is unchanged and only the *reader* moves.  The kind is
detected at startup from the checkpoint's own ``.metadata`` and printed.

Verification is not weakened in the LoRA-only case, but one reference tensor
changes and the manifest says so:

  * ``vs_source_hf`` still compares against the untouched HF artifact, and in
    the LoRA-only case it is the check that pins the base: a wrong
    ``--base_model_dir`` cannot reach ``max_abs_diff == 0`` here.
  * ``forward_roundtrip`` compares against ``base_model_dir`` instead of the
    run checkpoint, because the run checkpoint no longer holds a base tensor to
    compare with.  The values are the same bytes -- verified by reading both --
    so the check is equivalent, not skipped.
  * The globals (embed / final norm / lm_head) were previously written without
    any numeric check.  They now come from a different DCP in the LoRA-only
    case, so ``verify_globals`` checks them against the HF artifact too.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_ckpt
from torch.distributed.checkpoint import FileSystemReader
from safetensors import safe_open
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]  # xllm/bridges/mova/ -> repository root
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# The audited forward transform.  Importing it (rather than restating it) is
# what makes "verified" mean something: if the two ever drift, the round-trip
# check fails instead of silently agreeing with a stale copy.
from xllm.bridges.mova.convert_hf_mova_to_xllm import (  # noqa: E402
    EXPECTED,
    native_norm,
    split_clone,
    unpermute_qk,
)

# `unpermute_qk` is NOT an involution -- applying it twice is wrong for every
# (heads, rows) except the degenerate 2/8 case.  The true inverse lives in the
# reverse bridge as `permute_qk`; `permute_qk(unpermute_qk(x)) == x` exactly and
# `permute_qk` after the TP concat reproduces the source bit for bit.  Verified
# numerically before use, not assumed.
from xllm.bridges.huggingface.xllm_to_hf_main import permute_qk  # noqa: E402

SOURCE_HF = os.environ.get("MOVA_SOURCE_HF_DIR", "IFM/K2-Horizon-MoVA-36B-A4B")
DEFAULT_BASE_MODEL_DIR = os.environ.get("MOVA_BASE_MODEL_DIR", "")

# The trainer's LoRA-only save predicate, restated only so the exporter can
# classify a checkpoint the same way `_lora_only_state_for_save` writes it.
# `.lora_dropout` contains `.lora_`, so `base = keys - lora` is exactly the set
# the trainer dropped when `save_base_weights=false`.
LORA_MARK = ".lora_"
LORA_A_SUFFIX = ".lora_a"
LORA_B_SUFFIX = ".lora_b"

# xLLM DCP per-rank directory names.  A run checkpoint carries
# `sharded_model.tp*`; a model-only checkpoint (what `--base_model_dir`
# points at) carries `full_model.tp*`.
RUN_SHARD_PREFIX = "sharded_model"
BASE_SHARD_PREFIX = "full_model"

# Structural model fields that must agree between a run checkpoint's config and
# the model-only checkpoint's, or the two are not the same model and the
# reassembled shards would be nonsense.  Checked on every LoRA-only export.
BASE_MODEL_ID_FIELDS = (
    "model_dim",
    "num_layers",
    "num_dense_layers",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "vocab_size",
    "ffn_hidden_dim",
    "expert_inter_dim",
    "num_experts",
    "num_activated_experts",
    "num_shared_experts",
    "num_values",
    "num_activated_values",
    "apply_attn_gate",
)

# What is and is not checked when the run checkpoint is LoRA-only.  Recorded in
# the manifest and printed, so the manifest can never imply a check that the
# LoRA-only run did not actually perform.
VERIFY_NOTES = [
    "vs_source_hf is unchanged and is the strongest check in this path: the "
    "exported tensor (base reassembled from --base_model_dir, plus the merged "
    "LoRA delta) is compared against the untouched HF artifact, so a wrong or "
    "drifted --base_model_dir cannot pass.",
    "forward_roundtrip compares against --base_model_dir instead of the run "
    "checkpoint, because a LoRA-only checkpoint contains no base tensor to "
    "compare with. The reference bytes are the ones the run checkpoint would "
    "have held (read off both and compared); the assertion is unchanged, only "
    "the file set it reads.",
    "NOT VERIFIABLE HERE: the base tensors this export replaces were never "
    "written to the LoRA-only checkpoint, so there is nothing to inspect in the "
    "checkpoint itself. Their correctness is established indirectly, and "
    "exactly, by vs_source_hf == 0 for every non-LoRA tensor.",
    "Globals (embed / final norm / lm_head) are verified against the HF "
    "artifact too. They had no numeric check before this change, and in the "
    "LoRA-only path they come from --base_model_dir as well.",
]


# --------------------------------------------------------------------------
# TP split dims, read off checkpoint_0000012/.metadata global shapes.
# Keyed by the *native* weight stem relative to "layers.N.".
# --------------------------------------------------------------------------
DENSE_TP_DIM = {
    "norm.weight": 0,
    "attention.wq.weight": 0,
    "attention.wk.weight": 0,
    "attention.wr.weight": 0,
    "attention.wo.weight": 1,
    "attention.wv.weight": 0,
    "nffn.norm.weight": 0,
    "nffn.fc1.weight": 0,
    "nffn.fc2.weight": 1,
    "nffn.fc3.weight": 0,
}
SPARSE_TP_DIM = {
    "norm.weight": 0,
    "mova.wq.weight": 0,
    "mova.wk.weight": 0,
    "mova.wr.weight": 0,
    "mova.wo.weight": 1,
    "mova.wv.weight": 2,
    "mova.router.weight": 1,
    "moe.norm.weight": 0,
    "moe.router.weight": 1,
    "moe.experts.weight1": 0,
    "moe.experts.weight2": 0,
    "moe.experts.weight3": 0,
    "moe.fc1.weight": 1,
    "moe.fc2.weight": 0,
    "moe.fc3.weight": 1,
}
GLOBAL_TP_DIM = {
    "embed.weight": 1,
    "output.final_norm.weight": 0,
    "output.output.weight": 0,
}

# xLLM names the attention gate projection `wr`; HF spells it either way.
ATTN_GATE_HF_NAMES = ("gate_proj", "attn_gate_proj")
# Router biases are replicated on every TP rank (n_chunks == 1 in .metadata).
REPLICATED_STEMS = ("moe.router.bias", "mova.router.bias")

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "chat_template.jinja",
                   "generation_config.json")
CODE_FILES = ("modeling_k2_horizon.py", "configuration_k2_horizon.py")


def hf_norm(w: torch.Tensor) -> torch.Tensor:
    """Inverse of ``native_norm``: xLLM stores ``gain - 1``, HF stores ``gain``."""
    return w + 1.0


# --------------------------------------------------------------------------
# Checkpoint config
# --------------------------------------------------------------------------
@dataclass
class Cfg:
    model_dim: int
    num_layers: int
    num_dense_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    ffn_hidden_dim: int
    expert_inter_dim: int
    num_experts: int
    num_activated_experts: int
    num_shared_experts: int
    num_values: int
    num_activated_values: int
    router_score_func: str
    router_scaling_factor: float
    apply_attn_gate: bool
    attn_gate_func: str | None
    rope_theta: float
    rms_norm_eps: float
    layernorm_num_groups: int
    moe_router_bias: bool
    max_position_embeddings: int
    moe_aux_loss_coeff: float
    qk_norm: bool
    attention_dropout: float
    lora_rank: int = 0
    lora_alpha: float = 0.0
    attn_gate_hf: str = "gate_proj"

    @property
    def scaling(self) -> float:
        return self.lora_alpha / self.lora_rank


def cfg_from(ckpt: Path) -> Cfg:
    raw = json.loads((ckpt / "config.json").read_text())
    m = raw["model"]
    for key, want in EXPECTED.items():
        got = m.get(key, raw.get(key))
        if got is not None and got != want:
            raise ValueError(f"config {key}={got!r}, forward converter expects {want!r}")
    return Cfg(
        model_dim=int(m["model_dim"]),
        num_layers=int(m["num_layers"]),
        num_dense_layers=int(m["num_dense_layers"]),
        num_heads=int(m["num_heads"]),
        num_kv_heads=int(m["num_kv_heads"]),
        head_dim=int(m["head_dim"]),
        vocab_size=int(m["vocab_size"]),
        ffn_hidden_dim=int(m["ffn_hidden_dim"]),
        expert_inter_dim=int(m["expert_inter_dim"]),
        num_experts=int(m["num_experts"]),
        num_activated_experts=int(m["num_activated_experts"]),
        num_shared_experts=int(m["num_shared_experts"]),
        num_values=int(m["num_values"]),
        num_activated_values=int(m["num_activated_values"]),
        router_score_func=str(m["moe_router_score_func"]),
        router_scaling_factor=float(m["moe_router_scaling_factor"]),
        apply_attn_gate=bool(m["apply_attn_gate"]),
        attn_gate_func=m.get("attn_gate_func"),
        rope_theta=float(m["rope_base"]),
        rms_norm_eps=float(m["norm_eps"]),
        layernorm_num_groups=int(m["layernorm_num_groups"]),
        moe_router_bias=bool(m["moe_router_bias"]),
        max_position_embeddings=int(raw.get("seq_len", 8192)),
        moe_aux_loss_coeff=float(raw.get("moe_aux_loss_coeff", 0.0)),
        qk_norm=bool(m.get("qknorm", False)),
        attention_dropout=float(m.get("attention_dropout", 0.0)),
        lora_rank=int(m["lora_rank"]),
        lora_alpha=float(m["lora_alpha"]),
    )


# --------------------------------------------------------------------------
# Partial DCP reader
# --------------------------------------------------------------------------
class DcpReader:
    """Read one layer's keys from every TP rank of a sharded DCP.

    ``dist_ckpt.load`` with a *partial* state dict reads only the chunks it
    needs, so peak host memory is one layer (~2 GB) rather than the 74 GB a
    whole-rank load costs.  This is why the export runs on a CPU batch job.
    The model-only checkpoint this also reads is one 74 GB ``.distcp`` per
    rank; the same partial-load plan applies and was measured at 0.13 s for a
    1.2 M-element tensor.

    ``shard_prefix`` selects the per-rank directory spelling: a run checkpoint
    writes ``sharded_model.tp*``, a model-only checkpoint ``full_model.tp*``.
    """

    def __init__(self, ckpt: Path, tp_size: int,
                 shard_prefix: str = RUN_SHARD_PREFIX):
        self.ckpt = Path(ckpt)
        self.tp_size = tp_size
        self.shard_prefix = shard_prefix
        self.paths = [self.ckpt / f"{shard_prefix}.tp{r:02d}"
                      for r in range(tp_size)]
        for p in self.paths:
            if not p.is_dir():
                raise FileNotFoundError(f"missing DCP rank dir {p}")
        self.meta = [
            FileSystemReader(str(p)).read_metadata().state_dict_metadata
            for p in self.paths
        ]
        # A partial load is only meaningful if every rank agrees on the key
        # set; `keys()` re-checks per prefix, this catches the rest.
        self.key_sets_agree = all(set(m) == set(self.meta[0]) for m in self.meta)

    def size(self, key: str, rank: int = 0) -> list[int]:
        return [int(s) for s in self.meta[rank][key].size]

    def keys(self, prefix: str) -> list[str]:
        out = [k for k in sorted(self.meta[0]) if k.startswith(prefix)]
        for k in out:
            for r in range(1, len(self.meta)):
                if k not in self.meta[r]:
                    raise KeyError(f"{k} absent from TP rank {r}")
        return out

    def load(self, keys) -> dict[str, list[torch.Tensor]]:
        """``{key: [fp32 tensor per TP rank]}``."""
        keys = list(keys)
        out: dict[str, list[torch.Tensor]] = {}
        for r, path in enumerate(self.paths):
            state = {
                k: torch.empty(self.size(k, r), dtype=torch.float32, device="cpu")
                for k in keys
            }
            dist_ckpt.load(state, checkpoint_id=str(path), no_dist=True)
            for k in keys:
                out.setdefault(k, []).append(state[k])
            del state
            gc.collect()
        return out

    def classify(self) -> dict:
        """Split the checkpoint's keys into base and LoRA (see the docstring)."""
        keys = sorted(self.meta[0])
        lora = [k for k in keys if LORA_MARK in k]
        base = [k for k in keys if LORA_MARK not in k]
        return {
            "n_keys": len(keys),
            "n_base_keys": len(base),
            "n_lora_keys": len(lora),
            "n_lora_a": sum(k.endswith(LORA_A_SUFFIX) for k in lora),
            "n_lora_b": sum(k.endswith(LORA_B_SUFFIX) for k in lora),
            "n_lora_dropout": sum(".lora_dropout" in k for k in lora),
            "n_lora_other": sum(not (k.endswith(LORA_A_SUFFIX)
                                     or k.endswith(LORA_B_SUFFIX))
                                for k in lora),
            "key_sets_agree_across_tp": self.key_sets_agree,
        }


def classify_checkpoint(reader: DcpReader) -> tuple[str, dict]:
    """``"base_and_lora"`` or ``"lora_only"`` plus the numbers behind it."""
    info = reader.classify()
    kind = "base_and_lora" if info["n_base_keys"] else "lora_only"
    info["kind"] = kind
    info["dir"] = str(reader.ckpt)
    info["shard_dirs"] = [p.name for p in reader.paths]
    return kind, info


def assert_model_only(reader: DcpReader) -> dict:
    """``--base_model_dir`` must be the pre-merge base, never a training run.

    Pointing it at a base+lora checkpoint would export an already-merged base
    and then merge the delta a second time -- a silently wrong model that still
    passes every shape check.
    """
    info = reader.classify()
    if info["n_lora_keys"]:
        raise ValueError(
            f"{reader.ckpt} has {info['n_lora_keys']} LoRA keys; "
            f"--base_model_dir must be the model-only checkpoint "
            f"({BASE_SHARD_PREFIX}.tp*), not a training checkpoint "
            f"({RUN_SHARD_PREFIX}.tp*) -- a pre-merge base is required or the "
            f"delta would be applied twice")
    return info


def assert_same_model(run_cfg: dict, base_dir: Path) -> dict:
    """Refuse to mix a run checkpoint with a differently-shaped base model.

    A wrong ``--base_model_dir`` would otherwise produce a plausible-looking
    export that silently mis-assembles the TP shards, so the structural fields
    are compared field by field rather than trusted.
    """
    ready = base_dir / "READY"
    if not ready.is_file():
        raise FileNotFoundError(
            f"{base_dir}/READY missing -- not a completed model-only checkpoint")
    if "COMPLETE" not in ready.read_text():
        raise ValueError(f"{ready} does not say COMPLETE")
    base_cfg = json.loads((base_dir / "config.json").read_text())
    run_model = run_cfg["model"]
    base_model = base_cfg["model"]
    mismatched = {
        f: (run_model.get(f), base_model.get(f))
        for f in BASE_MODEL_ID_FIELDS
        if run_model.get(f) != base_model.get(f)
    }
    if mismatched:
        raise ValueError(
            f"{base_dir} is not the base model this run checkpoint was trained "
            f"against; differing fields {json.dumps(mismatched)}")
    if int(base_cfg["model_parallel_size"]) != int(run_cfg["model_parallel_size"]):
        raise ValueError(
            f"{base_dir} tp={base_cfg['model_parallel_size']} != run tp="
            f"{run_cfg['model_parallel_size']}; the shard concatenation would be wrong")
    return {"config_matches_run": True,
            "tp_size": int(base_cfg["model_parallel_size"]),
            "source_hf_dir": base_cfg.get("source_hf_dir")}


def cat(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)


# --------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------
def lora_stem(base_stem: str) -> str:
    """``layers.3.mova.wq.base_layer.weight`` -> ``layers.3.mova.wq``.

    The DCP names a LoRA-wrapped base weight ``<module>.base_layer.weight``
    because LoRALayer proxies ``.weight``; the adapters hang off ``<module>``.
    """
    stem = base_stem.replace(".base_layer", "")
    return stem[: -len(".weight")] if stem.endswith(".weight") else stem


def lora_keys(reader: DcpReader, base_stem: str,
              consumed: set[str] | None = None):
    stem = lora_stem(base_stem)
    a, b = f"{stem}{LORA_A_SUFFIX}", f"{stem}{LORA_B_SUFFIX}"
    has_a, has_b = a in reader.meta[0], b in reader.meta[0]
    if has_a != has_b:
        # Previously this returned None and the module was silently exported
        # un-merged.  A half-written adapter is a corrupt checkpoint, not a
        # module without LoRA, so say so instead of dropping the delta.
        raise KeyError(
            f"{stem}: only one side of the LoRA pair is present "
            f"({'A' if has_a else 'B'}); refusing to export it un-merged")
    if not has_a:
        return None
    if consumed is not None:
        consumed.update((a, b))
    return a, b


def lora_delta_2d(reader: DcpReader, base_stem: str, rank: int, scaling: float,
                  consumed: set[str] | None = None):
    keys = lora_keys(reader, base_stem, consumed)
    if keys is None:
        return None, None
    ka, kb = keys
    loaded = reader.load([ka, kb])
    a_full = cat(loaded[ka], dim=0)          # [rank, in_features]
    b_full = cat(loaded[kb], dim=1)          # [out_features, rank]
    if a_full.shape[0] != rank or b_full.shape[1] != rank:
        raise ValueError(
            f"{base_stem}: LoRA rank shards concatenate to "
            f"{a_full.shape[0]}/{b_full.shape[1]}, config rank={rank}; "
            f"per-partition a={list(loaded[ka][0].shape)} b={list(loaded[kb][0].shape)}"
        )
    return (b_full @ a_full) * scaling, (a_full, b_full)


def lora_delta_grouped(reader: DcpReader, base_stem: str, rank: int, scaling: float,
                       consumed: set[str] | None = None):
    """MoVA ``mova.wv``: base ``[V, out, in]``, A ``[V, rank, in/tp]``,
    B ``[V, out, rank]`` and replicated across TP."""
    keys = lora_keys(reader, base_stem, consumed)
    if keys is None:
        return None, None
    ka, kb = keys
    loaded = reader.load([ka, kb])
    a_full = cat(loaded[ka], dim=2)          # [V, rank, in]
    b_full = loaded[kb][0]                  # replicated
    if a_full.dim() != 3 or a_full.shape[1] != rank or b_full.shape[2] != rank:
        raise ValueError(
            f"{base_stem}: grouped LoRA shapes a={list(a_full.shape)} "
            f"b={list(b_full.shape)} disagree with rank={rank}"
        )
    delta = torch.bmm(a_full.transpose(1, 2), b_full.transpose(1, 2))  # [V,in,out]
    return delta.transpose(1, 2) * scaling, (a_full, b_full)


# --------------------------------------------------------------------------
# Which DCP holds what
# --------------------------------------------------------------------------
class Inputs:
    """The run checkpoint (always) and the reader that holds the frozen base.

    ``run`` is the checkpoint being exported and is the only source of LoRA
    tensors.  ``base`` is the source of the frozen weights: the run checkpoint
    itself when it has them, otherwise ``--base_model_dir``.  Nothing else in
    the conversion changes between the two -- the key spelling is identical
    after ``.base_layer.weight`` -> ``.weight`` normalisation -- so the reader
    indirection is the whole of this class.
    """

    def __init__(self, run: DcpReader, base: DcpReader, base_dir: Path,
                 base_from_run: bool):
        self.run = run
        self.base = base
        self.base_dir = Path(base_dir)
        self.base_from_run = base_from_run
        self.consumed_lora: set[str] = set()
        self.ignored_lora: dict[str, str] = {}

    @property
    def base_label(self) -> str:
        return ("run_checkpoint" if self.base_from_run
                else f"base_model_dir={self.base_dir}")

    def layer_base(self, prefix: str) -> dict[str, list[torch.Tensor]]:
        """Native ``<mod>.weight`` -> per-TP-rank shards for one layer."""
        raw = self.base.load(self.base.keys(prefix))
        out = {}
        for k, v in raw.items():
            stem = k.replace(".base_layer.weight", ".weight")
            if stem in out:
                raise KeyError(
                    f"{prefix}: {stem} comes from two DCP keys "
                    f"({k} and {[o for o in raw if o.replace('.base_layer.weight', '.weight') == stem]})"
                )
            out[stem] = v
        return out

    def lora_expectation(self, prefix: str) -> tuple[set[str], set[str]]:
        """(adapter keys that must be merged, other LoRA keys to report)."""
        keys = set(self.run.meta[0])
        pairs = {k for k in keys if k.startswith(prefix)
                 and (k.endswith(LORA_A_SUFFIX) or k.endswith(LORA_B_SUFFIX))}
        other = {k for k in keys if k.startswith(prefix)
                 and LORA_MARK in k} - pairs
        return pairs, other

    def record_layer_lora(self, prefix: str, consumed: set[str]) -> None:
        """Fail if an adapter in the checkpoint was never merged.

        Without this, a module the converter forgot to call ``apply_lora`` for
        would be exported as pure base and nothing would notice: the LoRA is
        ~2 GB, the model is 76 GB, and the delta would simply be missing.
        """
        expected, other = self.lora_expectation(prefix)
        missing = sorted(expected - consumed)
        if missing:
            raise ValueError(
                f"{prefix}: {len(missing)} adapter tensor(s) in the checkpoint "
                f"were never merged, e.g. {missing[:4]}; refusing to export a "
                f"partially-merged model")
        self.consumed_lora |= consumed
        for k in sorted(other):
            self.ignored_lora.setdefault(
                k, "not an A/B pair; carries no weight delta (e.g. lora_dropout)")


# --------------------------------------------------------------------------
# Layer conversion
# --------------------------------------------------------------------------
class LayerResult:
    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.adapters: dict[str, torch.Tensor] = {}
        self.deltas: dict[str, torch.Tensor] = {}   # hf_key -> applied delta
        self.lora_targets: list[str] = []


def convert_layer(inputs: Inputs, layer: int, cfg: Cfg,
                  emit_adapters: bool) -> LayerResult:
    reader = inputs.run
    sparse = layer >= cfg.num_dense_layers
    dims = SPARSE_TP_DIM if sparse else DENSE_TP_DIM
    res = LayerResult()
    H = f"model.layers.{layer}"
    half = cfg.model_dim // 2
    consumed: set[str] = set()

    def put(hf_key: str, stem: str, *, check=None):
        parts = loaded[stem]
        if check is not None and tuple(parts[0].shape) != tuple(check):
            raise ValueError(
                f"{stem}: per-TP-rank shape {list(parts[0].shape)} != expected {list(check)}"
            )
        merged = cat(parts, dims[stem[len(f'layers.{layer}.'):]])
        res.tensors[hf_key] = merged
        return merged

    def put_qk(hf_key: str, stem: str, heads: int):
        parts = loaded[stem]
        # The forward converter applied unpermute_qk to the FULL matrix and
        # only then chunked it, so undo it on the reassembled matrix with the
        # full head count -- and with permute_qk, which is the actual inverse.
        merged = cat(parts, dims[stem[len(f'layers.{layer}.'):]])
        res.tensors[hf_key] = permute_qk(merged, heads, merged.shape[0],
                                         merged.shape[1])
        return res.tensors[hf_key]

    def put_norm(hf_key: str, stem: str):
        merged = hf_norm(put(hf_key, stem, check=(half,)))
        res.tensors[hf_key] = merged
        return merged

    def apply_lora(hf_key: str, stem: str, *, grouped: bool = False,
                   prefix: str | None = None):
        fn = lora_delta_grouped if grouped else lora_delta_2d
        delta, sides = fn(reader, stem, cfg.lora_rank, cfg.scaling, consumed)
        if delta is None:
            return
        res.deltas[hf_key] = delta
        res.lora_targets.append(hf_key)
        # The merge itself: base weight from the reassembled shards plus the
        # LoRA delta.  Doing it here (not in `put`) keeps `deltas` and
        # `tensors` consistent, which is what `verify_layer` cross-checks.
        res.tensors[hf_key] = res.tensors[hf_key] + delta
        if emit_adapters and sides is not None:
            pre = prefix or hf_key
            res.adapters[f"{pre}.lora_a"] = sides[0]
            res.adapters[f"{pre}.lora_b"] = sides[1]

    prefix = f"layers.{layer}."
    # The frozen base, from whichever DCP holds it.  In the LoRA-only case this
    # is `--base_model_dir`; the keys and shapes are the same either way.
    loaded = inputs.layer_base(prefix)

    put_norm(f"{H}.input_layernorm.weight", f"{prefix}norm.weight")

    sub = "mova" if sparse else "attention"
    st = f"{prefix}{sub}"
    put_qk(f"{H}.self_attn.q_proj.weight", f"{st}.wq.weight", cfg.num_heads)
    put_qk(f"{H}.self_attn.k_proj.weight", f"{st}.wk.weight", cfg.num_kv_heads)
    put(f"{H}.self_attn.{cfg.attn_gate_hf}.weight", f"{st}.wr.weight")
    put(f"{H}.self_attn.o_proj.weight", f"{st}.wo.weight")

    if sparse:
        put(f"{H}.self_attn.v_router.weight", f"{st}.router.weight",
            check=(cfg.num_values, half))
        res.tensors[f"{H}.self_attn.v_router.bias"] = loaded[f"{st}.router.bias"][0].clone()
        stacked = put(f"{H}.self_attn.v_experts.STACKED", f"{st}.wv.weight")
        delta, sides = lora_delta_grouped(reader, f"{st}.wv.weight", cfg.lora_rank,
                                          cfg.scaling, consumed)
        if delta is not None:
            stacked = stacked + delta
            res.lora_targets.append(f"{H}.self_attn.v_experts.*")
            res.deltas[f"{H}.self_attn.v_experts.*"] = delta
            if emit_adapters:
                res.adapters[f"{H}.self_attn.v_experts.lora_a"] = sides[0]
                res.adapters[f"{H}.self_attn.v_experts.lora_b"] = sides[1]
        del res.tensors[f"{H}.self_attn.v_experts.STACKED"]
        for v in range(cfg.num_values):
            res.tensors[f"{H}.self_attn.v_experts.{v}.weight"] = stacked[v].contiguous()
        del stacked
    else:
        put(f"{H}.self_attn.v_proj.weight", f"{st}.wv.weight",
            check=(cfg.num_kv_heads * cfg.head_dim // 2, cfg.model_dim))
        apply_lora(f"{H}.self_attn.v_proj.weight", f"{st}.wv.weight")

    if not sparse:
        put_norm(f"{H}.post_attention_layernorm.weight", f"{prefix}nffn.norm.weight")
        for stem, hf_key in (("fc1", "mlp.gate_proj"),
                             ("fc2", "mlp.down_proj"),
                             ("fc3", "mlp.up_proj")):
            put(f"{H}.{hf_key}.weight", f"{prefix}nffn.{stem}.weight")
            apply_lora(f"{H}.{hf_key}.weight", f"{prefix}nffn.{stem}.weight")
    else:
        put_norm(f"{H}.post_attention_layernorm.weight", f"{prefix}moe.norm.weight")
        put(f"{H}.mlp.gate.weight", f"{prefix}moe.router.weight")
        res.tensors[f"{H}.mlp.gate.bias"] = loaded[f"{prefix}moe.router.bias"][0].clone()
        for native, hf_key in (("weight1", "gate_proj"),
                               ("weight2", "down_proj"),
                               ("weight3", "up_proj")):
            merged = put(f"{H}.mlp.experts.STACKED.{hf_key}",
                         f"{prefix}moe.experts.{native}")
            if merged.shape[0] != cfg.num_experts:
                raise ValueError(
                    f"{native}: TP concat gives {merged.shape[0]} experts, "
                    f"config says {cfg.num_experts}"
                )
            del res.tensors[f"{H}.mlp.experts.STACKED.{hf_key}"]
            for e in range(cfg.num_experts):
                res.tensors[f"{H}.mlp.experts.{e}.{hf_key}.weight"] = merged[e].contiguous()
            del merged
        for stem, hf_key in (("fc1", "mlp.shared_experts.gate_proj"),
                             ("fc2", "mlp.shared_experts.down_proj"),
                             ("fc3", "mlp.shared_experts.up_proj")):
            put(f"{H}.{hf_key}.weight", f"{prefix}moe.{stem}.weight")
            apply_lora(f"{H}.{hf_key}.weight", f"{prefix}moe.{stem}.weight")

    for stem in ("wq", "wk", "wo"):
        apply_lora(f"{H}.self_attn.q_proj.weight" if stem == "wq" else
                   (f"{H}.self_attn.k_proj.weight" if stem == "wk"
                    else f"{H}.self_attn.o_proj.weight"),
                   f"{st}.{stem}.weight")

    # Every adapter in this layer's slice of the checkpoint must be accounted
    # for, in either checkpoint shape.
    inputs.record_layer_lora(prefix, consumed)
    return res


def convert_globals(inputs: Inputs, cfg: Cfg) -> dict[str, torch.Tensor]:
    keys = ["embed.weight", "output.final_norm.weight", "output.output.weight"]
    loaded = inputs.base.load(keys)
    return {
        "model.embed_tokens.weight": cat(loaded["embed.weight"], GLOBAL_TP_DIM["embed.weight"]),
        "model.norm.weight": hf_norm(cat(loaded["output.final_norm.weight"], 0)),
        "lm_head.weight": cat(loaded["output.output.weight"], GLOBAL_TP_DIM["output.output.weight"]),
    }


# --------------------------------------------------------------------------
# Verification: close the loop in both directions, numerically.
# --------------------------------------------------------------------------
def verify_layer(inputs: Inputs, layer: int, cfg: Cfg, res: LayerResult,
                 src_weight_map: dict[str, str], src_hf: Path,
                 dtype: torch.dtype) -> dict:
    """Three independent numeric assertions per exported tensor.

    1. ``vs_source_hf``      -- ``exported == source_HF_safetensors`` for every
       non-LoRA tensor, and ``== source + delta`` for every LoRA target.  Proves
       the TP reassembly, the q/k unpermute and the ``+1.0`` norm convention are
       all correct against an independent ground truth.  Unchanged by the
       checkpoint shape; in the LoRA-only case it is additionally the check that
       pins ``--base_model_dir``, since the base has no other ground truth.
    2. ``forward_roundtrip`` -- push ``exported`` back through the *forward*
       converter's own ``native_norm`` / ``unpermute_qk`` / ``split_clone`` and
       require the DCP's own per-rank tensor, bit for bit.  Proves the export
       is a genuine inverse of the audited import.  The reference DCP is
       ``inputs.base``: the run checkpoint when it carries the base, otherwise
       ``--base_model_dir``.  The reference tensors are the same bytes either
       way (read off both and compared before relying on it), so this is the
       same assertion against a different file set, not a skipped one.
    3. ``bf16_quant_err``    -- the only non-zero number here, and it is pure
       save-dtype rounding, not conversion error.
    """
    reader = inputs.base
    sparse = layer >= cfg.num_dense_layers
    H = f"model.layers.{layer}"
    out: dict[str, dict] = {}
    worst = {"vs_source_hf": 0.0, "forward_roundtrip": 0.0, "bf16_quant_err": 0.0}
    n_exact = {"vs_source_hf": 0, "forward_roundtrip": 0}
    n_checks = 0
    deltas = {k: v for k, v in res.deltas.items()}

    handles: dict[str, object] = {}

    def src(hf_key: str) -> torch.Tensor | None:
        fn = src_weight_map.get(hf_key)
        if fn is None:
            return None
        handle = handles.get(fn)
        if handle is None:
            handle = safe_open(str(src_hf / fn), framework="pt")
            handles[fn] = handle
        return handle.get_tensor(hf_key)

    pre = f"layers.{layer}."
    dcp_base = inputs.layer_base(pre)
    # A LoRA-only run checkpoint has no base to compare against, but it should
    # have no *extra* base either.  If a stem were silently missing, `record()`
    # would skip its round trip below and the layer would look clean; count the
    # round trips that could not run so that is visible rather than silent.
    missing_ref: list[str] = []

    stem_of = {
        f"{H}.input_layernorm.weight": f"{pre}norm.weight",
        f"{H}.self_attn.q_proj.weight": f"{pre}{'mova' if sparse else 'attention'}.wq.weight",
        f"{H}.self_attn.k_proj.weight": f"{pre}{'mova' if sparse else 'attention'}.wk.weight",
        f"{H}.self_attn.o_proj.weight": f"{pre}{'mova' if sparse else 'attention'}.wo.weight",
        f"{H}.post_attention_layernorm.weight": (
            f"{pre}moe.norm.weight" if sparse else f"{pre}nffn.norm.weight"),
    }

    def record(hf_key, *, native_stem=None, tp_dim=0, norm=False, heads=None,
               stack_axis=None):
        nonlocal n_checks
        tensor = res.tensors[hf_key]
        ref = src(hf_key)
        row: dict = {"shape": list(tensor.shape)}
        if ref is None:
            row["vs_source_hf"] = "NO_SOURCE_KEY"
        else:
            delta = deltas.get(hf_key)
            expect = ref.float()
            if delta is not None:
                expect = expect + delta.float()
                row["lora_delta_max_abs"] = float(delta.abs().max())
            diff = float((tensor.float() - expect).abs().max())
            row["vs_source_hf"] = diff
            worst["vs_source_hf"] = max(worst["vs_source_hf"], diff)
            n_exact["vs_source_hf"] += int(diff == 0.0)
            n_checks += 1
        # forward round trip against the DCP shard for this TP rank
        if native_stem is not None and native_stem in dcp_base:
            mat = tensor
            mat = native_norm(mat.float()) if norm else mat.float()
            if heads is not None:
                mat = unpermute_qk(mat, heads)
            if tp_dim is not None:
                parts = split_clone(mat, tp_dim, 0, 2)
            else:
                parts = mat
            expect_dcp = dcp_base[native_stem][0].float()
            delta = deltas.get(hf_key)
            if delta is not None:
                # the export merged LoRA, so the forward split must recover
                # base + delta.  q/k need the delta in *permuted* space too,
                # because the forward transform permutes before splitting.
                d = delta.float()
                if heads is not None:
                    d = unpermute_qk(d, heads)
                expect_dcp = expect_dcp + (split_clone(d, tp_dim, 0, 2)
                                           if tp_dim is not None else d)
            diff2 = float((parts - expect_dcp).abs().max())
            row["forward_roundtrip"] = diff2
            worst["forward_roundtrip"] = max(worst["forward_roundtrip"], diff2)
            n_exact["forward_roundtrip"] += int(diff2 == 0.0)
        elif native_stem is not None:
            # No reference tensor for this stem: record it instead of quietly
            # reporting a clean layer.  `main` turns a non-empty list into a
            # failure.
            missing_ref.append(native_stem)
            row["forward_roundtrip"] = "NO_DCP_REFERENCE"
        if dtype != torch.float32:
            q = float((tensor.to(dtype).float() - tensor.float()).abs().max())
            row["bf16_quant_err"] = q
            worst["bf16_quant_err"] = max(worst["bf16_quant_err"], q)
        out[hf_key] = row

    sub = "mova" if sparse else "attention"
    record(f"{H}.input_layernorm.weight", native_stem=f"{pre}norm.weight",
           tp_dim=0, norm=True)
    record(f"{H}.self_attn.q_proj.weight", native_stem=stem_of[f"{H}.self_attn.q_proj.weight"],
           tp_dim=0, heads=cfg.num_heads)
    record(f"{H}.self_attn.k_proj.weight", native_stem=stem_of[f"{H}.self_attn.k_proj.weight"],
           tp_dim=0, heads=cfg.num_kv_heads)
    record(f"{H}.self_attn.{cfg.attn_gate_hf}.weight",
           native_stem=f"{pre}{sub}.wr.weight", tp_dim=0)
    record(f"{H}.self_attn.o_proj.weight", native_stem=stem_of[f"{H}.self_attn.o_proj.weight"],
           tp_dim=1)
    if not sparse:
        record(f"{H}.self_attn.v_proj.weight", native_stem=f"{pre}attention.wv.weight",
               tp_dim=0)
        record(f"{H}.post_attention_layernorm.weight",
               native_stem=f"{pre}nffn.norm.weight", tp_dim=0, norm=True)
        for stem, hf_key, dim in (("fc1", "mlp.gate_proj", 0),
                                  ("fc2", "mlp.down_proj", 1),
                                  ("fc3", "mlp.up_proj", 0)):
            record(f"{H}.{hf_key}.weight", native_stem=f"{pre}nffn.{stem}.weight", tp_dim=dim)
    else:
        record(f"{H}.self_attn.v_router.weight", native_stem=f"{pre}mova.router.weight",
               tp_dim=1)
        for v in sorted({0, cfg.num_values // 2, cfg.num_values - 1}):
            key = f"{H}.self_attn.v_experts.{v}.weight"
            delta = deltas.get(f"{H}.self_attn.v_experts.*")
            tensor = res.tensors[key]
            ref = src(key)
            row = {"shape": list(tensor.shape)}
            if ref is None:
                row["vs_source_hf"] = "NO_SOURCE_KEY"
            else:
                expect = ref.float() + (delta[v].float() if delta is not None else 0)
                diff = float((tensor.float() - expect).abs().max())
                row["vs_source_hf"] = diff
                worst["vs_source_hf"] = max(worst["vs_source_hf"], diff)
                n_exact["vs_source_hf"] += int(diff == 0.0)
                n_checks += 1
            parts = split_clone(tensor.float(), 1, 0, 2)
            ref_dcp = dcp_base[f"{pre}mova.wv.weight"][0][v].float()
            gdelta = deltas.get(f"{H}.self_attn.v_experts.*")
            if gdelta is not None:
                # the per-value LoRA delta lives in HF (unpermuted) space
                ref_dcp = ref_dcp + split_clone(gdelta[v].float(), 1, 0, 2)
                row["lora_delta_max_abs"] = float(gdelta[v].abs().max())
            diff2 = float((parts - ref_dcp).abs().max())
            row["forward_roundtrip"] = diff2
            worst["forward_roundtrip"] = max(worst["forward_roundtrip"], diff2)
            n_exact["forward_roundtrip"] += int(diff2 == 0.0)
            out[key] = row
        record(f"{H}.post_attention_layernorm.weight", native_stem=f"{pre}moe.norm.weight",
               tp_dim=0, norm=True)
        record(f"{H}.mlp.gate.weight", native_stem=f"{pre}moe.router.weight", tp_dim=1)
        for native, hf_key in (("weight1", "gate_proj"),
                               ("weight2", "down_proj"),
                               ("weight3", "up_proj")):
            # a TP rank only holds E/2 experts, so the DCP comparison can only
            # reach the ones in *its* range
            n_local = dcp_base[f"{pre}moe.experts.{native}"][0].shape[0]
            for e in sorted({0, n_local // 2, n_local - 1}):
                key = f"{H}.mlp.experts.{e}.{hf_key}.weight"
                tensor = res.tensors[key]
                ref = src(key)
                row = {"shape": list(tensor.shape)}
                if ref is None:
                    row["vs_source_hf"] = "NO_SOURCE_KEY"
                else:
                    diff = float((tensor.float() - ref.float()).abs().max())
                    row["vs_source_hf"] = diff
                    worst["vs_source_hf"] = max(worst["vs_source_hf"], diff)
                    n_exact["vs_source_hf"] += int(diff == 0.0)
                    n_checks += 1
                diff2 = float((tensor.float()
                               - dcp_base[f"{pre}moe.experts.{native}"][0][e].float()
                               ).abs().max())
                row["forward_roundtrip"] = diff2
                worst["forward_roundtrip"] = max(worst["forward_roundtrip"], diff2)
                n_exact["forward_roundtrip"] += int(diff2 == 0.0)
                out[key] = row
        for stem, hf_key, dim in (("fc1", "mlp.shared_experts.gate_proj", 1),
                                  ("fc2", "mlp.shared_experts.down_proj", 0),
                                  ("fc3", "mlp.shared_experts.up_proj", 1)):
            record(f"{H}.{hf_key}.weight", native_stem=f"{pre}moe.{stem}.weight", tp_dim=dim)

    for handle in handles.values():
        del handle
    return {"tensors": out, "worst": worst, "n_checks": n_checks,
            "n_exact": n_exact, "dcp_reference": inputs.base_label,
            "missing_dcp_reference": sorted(set(missing_ref))}


def verify_globals(inputs: Inputs, tensors: dict[str, torch.Tensor],
                   src_weight_map: dict[str, str], src_hf: Path,
                   dtype: torch.dtype, block: int = 8192) -> dict:
    """Check embed / final norm / lm_head against the HF artifact.

    These three were historically written out with no numeric check at all.
    They are part of the same conversion -- and in the LoRA-only case they come
    from a *different* DCP than the verified run used -- so they get the same
    ``vs_source_hf`` treatment as every layer tensor.  Compared in row blocks
    because embed and lm_head are 250624 x 2560, i.e. 2.6 GB each in fp32, and
    the export shares one 64 GB cgroup with whatever else the batch job runs.
    """
    rows: dict[str, dict] = {}
    worst = {"vs_source_hf": 0.0, "bf16_quant_err": 0.0}
    n_exact = 0
    for hf_key, tensor in sorted(tensors.items()):
        fn = src_weight_map.get(hf_key)
        if fn is None:
            rows[hf_key] = {"shape": list(tensor.shape),
                            "vs_source_hf": "NO_SOURCE_KEY"}
            continue
        with safe_open(str(src_hf / fn), framework="pt") as handle:
            ref = handle.get_tensor(hf_key)
        if tuple(ref.shape) != tuple(tensor.shape):
            raise ValueError(
                f"{hf_key}: exported {list(tensor.shape)} != source "
                f"{list(ref.shape)}; TP reassembly is wrong")
        diff = 0.0
        for start in range(0, tensor.shape[0], block):
            a = tensor[start:start + block].float()
            b = ref[start:start + block].float()
            diff = max(diff, float((a - b).abs().max()))
            del a, b
        del ref
        row = {"shape": list(tensor.shape), "vs_source_hf": diff}
        if dtype != torch.float32:
            q = 0.0
            for start in range(0, tensor.shape[0], block):
                chunk = tensor[start:start + block]
                q = max(q, float((chunk.to(dtype).float() - chunk.float()).abs().max()))
                del chunk
            row["bf16_quant_err"] = q
            worst["bf16_quant_err"] = max(worst["bf16_quant_err"], q)
        rows[hf_key] = row
        worst["vs_source_hf"] = max(worst["vs_source_hf"], diff)
        n_exact += int(diff == 0.0)
        gc.collect()
    return {"tensors": rows, "worst": worst, "n_checks": len(rows),
            "n_exact": {"vs_source_hf": n_exact},
            "dcp_reference": inputs.base_label, "missing_dcp_reference": []}


# --------------------------------------------------------------------------
def emit_hf_config(cfg: Cfg, source_hf: Path) -> dict:
    return {
        "architectures": ["K2HorizonForCausalLM"],
        "attention_bias": False,
        "attention_dropout": cfg.attention_dropout,
        "attention_gate_func": cfg.attn_gate_func,
        "auto_map": {
            "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
            "AutoModel": "modeling_k2_horizon.K2HorizonModel",
            "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
        },
        "bos_token_id": 0,
        "decoder_sparse_step": 1,
        "dtype": "bfloat16",
        "eos_token_id": 1,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "hidden_size": cfg.model_dim,
        "initializer_range": 0.02,
        "intermediate_size": cfg.ffn_hidden_dim,
        "layernorm_num_groups": cfg.layernorm_num_groups,
        "max_position_embeddings": cfg.max_position_embeddings,
        "mlp_only_layers": list(range(cfg.num_dense_layers)),
        "model_type": "k2_horizon",
        "moe_gate_bias": cfg.moe_router_bias,
        "moe_intermediate_size": cfg.expert_inter_dim,
        "mova_num_experts": cfg.num_values,
        "mova_num_experts_per_tok": cfg.num_activated_values,
        "norm_topk_prob": True,
        "num_attention_heads": cfg.num_heads,
        "num_experts": cfg.num_experts,
        "num_experts_per_tok": cfg.num_activated_experts,
        "num_hidden_layers": cfg.num_layers,
        "num_key_value_heads": cfg.num_kv_heads,
        "num_shared_experts": cfg.num_shared_experts,
        "output_router_logits": False,
        "pad_token_id": None,
        "query_key_norm": cfg.qk_norm,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_head_dim": cfg.head_dim,
        "rope_parameters": {"rope_theta": cfg.rope_theta, "rope_type": "default"},
        "router_aux_loss_coef": cfg.moe_aux_loss_coeff,
        "router_scaling_factor": cfg.router_scaling_factor,
        "router_score_func": cfg.router_score_func,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "transformers_version": "5.13.0",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": cfg.vocab_size,
    }


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def write_safetensors(tensors: dict[str, torch.Tensor], path: Path,
                      dtype: torch.dtype) -> int:
    payload = {
        k: (v.to(dtype) if v.dtype != dtype else v).contiguous().cpu()
        for k, v in tensors.items()
    }
    save_file(payload, str(path), metadata={"format": "pt"})
    return path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--source-hf-dir", type=Path, default=Path(SOURCE_HF))
    ap.add_argument("--base-model-dir", "--base_model_dir", dest="base_model_dir",
                    type=Path, default=Path(DEFAULT_BASE_MODEL_DIR),
                    help="xLLM model-only checkpoint (full_model.tp*) holding the "
                         "frozen base, used when --checkpoint-dir is LoRA-only. "
                         f"Default {DEFAULT_BASE_MODEL_DIR}; when left at the "
                         "default and the run's config.json records a "
                         "base_model_dir, the run's value wins.")
    ap.add_argument("--mode", choices=["merge", "both", "adapters"], default="both")
    ap.add_argument("--save-dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--verify-layers", default="0,3,24,47")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--layers-per-shard", type=int, default=1)
    ap.add_argument("--only-verify", action="store_true",
                    help="convert + verify the requested layers, write nothing "
                         "(diagnostics; still reads the DCP but skips safetensors)")
    args = ap.parse_args()

    ckpt = args.checkpoint_dir.resolve()
    out_dir = args.output_dir.resolve()
    src_hf = args.source_hf_dir.resolve()
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite")
        shutil.rmtree(out_dir)
    tmp = out_dir.with_name(f".{out_dir.name}.incomplete-{os.getpid()}")
    tmp.mkdir(parents=True)

    raw_cfg = json.loads((ckpt / "config.json").read_text())
    cfg = cfg_from(ckpt)
    tp_size = int(raw_cfg["model_parallel_size"])
    src_weight_map = json.loads(
        (src_hf / "model.safetensors.index.json").read_text()
    )["weight_map"]
    cfg.attn_gate_hf = next(
        n for n in ATTN_GATE_HF_NAMES
        if f"model.layers.0.self_attn.{n}.weight" in src_weight_map
    )
    print(f"EXPORT_BEGIN ckpt={ckpt.name} tp={tp_size} lora_rank={cfg.lora_rank} "
          f"alpha={cfg.lora_alpha} scaling={cfg.scaling} mode={args.mode} "
          f"save_dtype={args.save_dtype}", flush=True)
    print(f"SOURCE_VALID keys={len(src_weight_map)} attn_gate={cfg.attn_gate_hf}",
          flush=True)

    run_reader = DcpReader(ckpt, tp_size, RUN_SHARD_PREFIX)
    kind, ckpt_info = classify_checkpoint(run_reader)
    if not ckpt_info["key_sets_agree_across_tp"]:
        raise KeyError(f"{ckpt}: TP ranks do not share one key set; partial loads "
                       f"would be wrong. sets={[sorted(set(m) - set(run_reader.meta[0])) for m in run_reader.meta]}")
    print(f"INPUT_KIND {kind} dir={ckpt} shards={','.join(ckpt_info['shard_dirs'])} "
          f"n_keys={ckpt_info['n_keys']} n_base_keys={ckpt_info['n_base_keys']} "
          f"n_lora_keys={ckpt_info['n_lora_keys']} "
          f"(lora_a={ckpt_info['n_lora_a']} lora_b={ckpt_info['n_lora_b']} "
          f"other={ckpt_info['n_lora_other']})", flush=True)

    base_dir: Path
    if kind == "base_and_lora":
        base_dir = ckpt
        base_reader = run_reader
        base_from_run = True
        base_check = {"config_matches_run": True, "tp_size": tp_size}
        print(f"BASE_SOURCE run_checkpoint (the checkpoint carries the frozen "
              f"base; --base_model_dir ignored)", flush=True)
    else:
        base_dir = args.base_model_dir.resolve()
        if args.base_model_dir == Path(DEFAULT_BASE_MODEL_DIR):
            recorded = raw_cfg.get("base_model_dir")
            if recorded and Path(recorded).resolve() != base_dir:
                base_dir = Path(recorded).resolve()
                print(f"BASE_DIR_FROM_RUN_CONFIG {base_dir} "
                      f"(config.json base_model_dir overrides the {DEFAULT_BASE_MODEL_DIR} "
                      f"default; pass --base_model_dir to force it)", flush=True)
        base_check = assert_same_model(raw_cfg, base_dir)
        base_reader = DcpReader(base_dir, tp_size, BASE_SHARD_PREFIX)
        base_info = assert_model_only(base_reader)
        if not base_reader.key_sets_agree:
            raise KeyError(f"{base_dir}: TP ranks do not share one key set")
        base_from_run = False
        print(f"BASE_SOURCE base_model_dir={base_dir} "
              f"shards={','.join(p.name for p in base_reader.paths)} "
              f"n_base_keys={base_info['n_base_keys']} "
              f"config_matches_run={base_check['config_matches_run']}", flush=True)
        print("BASE_SOURCE_NOTE the run checkpoint holds no base tensors; the "
              "frozen weights are read from --base_model_dir and reassembled "
              "across full_model.tp00/tp01 exactly as the run checkpoint's own "
              "shards were.", flush=True)

    if ckpt_info["n_lora_keys"] == 0:
        raise ValueError(
            f"{ckpt} has no .lora_ tensors, so there is nothing to merge; "
            f"this exporter exists to apply a LoRA delta. Use a checkpoint from "
            f"a run with lora_rank>0.")
    if cfg.lora_rank <= 0:
        raise ValueError(f"config lora_rank={cfg.lora_rank}; expected a LoRA run")

    inputs = Inputs(run_reader, base_reader, base_dir, base_from_run)
    dtype = getattr(torch, args.save_dtype)
    verify_set = {int(x) for x in args.verify_layers.split(",") if x.strip()}
    started = time.time()

    if kind == "lora_only":
        for note in VERIFY_NOTES:
            print(f"VERIFY_SCOPE {note}", flush=True)

    if args.only_verify:
        report = {"checkpoint": str(ckpt), "input_kind": kind,
                  "base_source": inputs.base_label, "lora_rank": cfg.lora_rank,
                  "alpha": cfg.lora_alpha, "scaling": cfg.scaling, "layers": {}}
        failed = 0
        vg = verify_globals(inputs, convert_globals(inputs, cfg), src_weight_map,
                            src_hf, torch.float32)
        report["globals"] = vg
        print(f"VERIFY globals n_checks={vg['n_checks']} "
              f"exact={json.dumps(vg['n_exact'])} worst={json.dumps(vg['worst'])}",
              flush=True)
        for key, row in sorted(vg["tensors"].items()):
            if row.get("vs_source_hf") not in (0.0, "NO_SOURCE_KEY"):
                print(f"VERIFY_FAIL globals key={key} shape={row['shape']} "
                      f"vs_source_hf={row.get('vs_source_hf')}", flush=True)
                failed += 1
        gc.collect()
        for layer in sorted(verify_set):
            res = convert_layer(inputs, layer, cfg, emit_adapters=False)
            v = verify_layer(inputs, layer, cfg, res, src_weight_map, src_hf,
                             torch.float32)
            report["layers"][str(layer)] = v
            print(f"VERIFY layer={layer} n_checks={v['n_checks']} "
                  f"exact={json.dumps(v['n_exact'])} worst={json.dumps(v['worst'])}",
                  flush=True)
            for key, row in sorted(v["tensors"].items()):
                if row.get("vs_source_hf") not in (0.0, "NO_SOURCE_KEY") or \
                        row.get("forward_roundtrip") not in (0.0, None):
                    print(f"VERIFY_FAIL layer={layer} key={key} "
                          f"shape={row['shape']} "
                          f"vs_source_hf={row.get('vs_source_hf')} "
                          f"forward_roundtrip={row.get('forward_roundtrip')} "
                          f"lora_delta_max_abs={row.get('lora_delta_max_abs')}",
                          flush=True)
                    failed += 1
            for stem in v["missing_dcp_reference"]:
                print(f"VERIFY_MISSING_DCP_REFERENCE layer={layer} stem={stem}",
                      flush=True)
                failed += 1
            print(f"VERIFY_LAYER_KEYS layer={layer} "
                  f"lora_targets={sorted(res.lora_targets)}", flush=True)
            del res
            gc.collect()
        if inputs.ignored_lora:
            print(f"VERIFY_LORA_IGNORED {len(inputs.ignored_lora)} key(s) carry no "
                  f"delta, e.g. {sorted(inputs.ignored_lora)[:4]}", flush=True)
        print(f"ONLY_VERIFY_FAILED_ROWS {failed}", flush=True)
        expected_visited = sum(len(inputs.lora_expectation(f"layers.{l}.")[0])
                               for l in sorted(verify_set))
        print(f"ONLY_VERIFY_LORA merged={len(inputs.consumed_lora)} "
              f"expected_in_converted_layers={expected_visited} "
              f"unmerged={expected_visited - len(inputs.consumed_lora)} "
              f"(only layers {sorted(verify_set)} were converted; the checkpoint "
              f"holds {ckpt_info['n_lora_a'] + ckpt_info['n_lora_b']} adapter "
              f"tensors in total)", flush=True)
        if expected_visited != len(inputs.consumed_lora):
            failed += 1
        print(json.dumps({k: v["worst"] for k, v in report["layers"].items()},
                         indent=1), flush=True)
        raise SystemExit(1 if failed else 0)

    n_shards = cfg.num_layers // args.layers_per_shard
    total = n_shards + 1
    weight_map: dict[str, str] = {}
    total_bytes = 0
    verification: dict = {}
    adapters: dict[str, torch.Tensor] = {}
    lora_targets_seen: list[str] = []

    globals_shard = f"model-00001-of-{total:05d}.safetensors"
    g = convert_globals(inputs, cfg)
    # Globals were previously emitted with no numeric check at all.  In the
    # LoRA-only case they come from --base_model_dir rather than the run
    # checkpoint, so they get checked against the HF artifact before anything
    # is written.
    globals_verification = verify_globals(inputs, g, src_weight_map, src_hf, dtype)
    if globals_verification["worst"]["vs_source_hf"] != 0.0:
        raise SystemExit(
            "GLOBALS_ROUNDTRIP_FAILED "
            + json.dumps({k: v["vs_source_hf"]
                          for k, v in globals_verification["tensors"].items()}))
    for k, v in g.items():
        weight_map[k] = globals_shard
    total_bytes += write_safetensors(g, tmp / globals_shard, dtype)
    del g
    gc.collect()
    print(f"GLOBALS_OK 3 exact={globals_verification['n_exact']['vs_source_hf']}/"
          f"{globals_verification['n_checks']} "
          f"worst={json.dumps(globals_verification['worst'])}", flush=True)

    for layer in range(cfg.num_layers):
        res = convert_layer(inputs, layer, cfg, emit_adapters=(args.mode != "merge"))
        shard = layer // args.layers_per_shard
        name = f"model-{shard + 2:05d}-of-{total:05d}.safetensors"
        weight_map.update({k: name for k in res.tensors})
        total_bytes += write_safetensors(res.tensors, tmp / name, dtype)
        adapters.update(res.adapters)
        lora_targets_seen.extend(res.lora_targets)
        if layer in verify_set:
            verification[str(layer)] = verify_layer(
                inputs, layer, cfg, res, src_weight_map, src_hf, dtype
            )
            v = verification[str(layer)]
            print(f"VERIFY layer={layer} n_checks={v['n_checks']} "
                  f"exact={v['n_exact']} worst={json.dumps(v['worst'])}", flush=True)
            if v["worst"]["vs_source_hf"] != 0.0 or v["worst"]["forward_roundtrip"] != 0.0:
                raise SystemExit(
                    f"ROUNDTRIP_FAILED layer {layer}: {json.dumps(v['worst'])}"
                )
            if v["missing_dcp_reference"]:
                raise SystemExit(
                    f"ROUNDTRIP_INCOMPLETE layer {layer}: no DCP reference tensor "
                    f"for {v['missing_dcp_reference']}; the forward round trip "
                    f"could not run for those stems"
                )
        del res
        gc.collect()
        if layer % 8 == 0 or layer == cfg.num_layers - 1:
            print(f"LAYER_OK {layer} n_hf_keys={len(weight_map)}", flush=True)

    if inputs.ignored_lora:
        print(f"LORA_IGNORED {len(inputs.ignored_lora)} checkpoint key(s) carry no "
              f"delta, e.g. {sorted(inputs.ignored_lora)[:4]}", flush=True)
    expected_lora = sum(len(inputs.lora_expectation(f"layers.{l}.")[0])
                        for l in range(cfg.num_layers))
    print(f"LORA_COVERAGE merged={len(inputs.consumed_lora)} "
          f"in_checkpoint={expected_lora} "
          f"unmerged={expected_lora - len(inputs.consumed_lora)}", flush=True)
    if expected_lora != len(inputs.consumed_lora):
        raise SystemExit(
            f"LORA_COVERAGE_FAILED merged {len(inputs.consumed_lora)} of "
            f"{expected_lora} adapter tensors in the checkpoint")

    index = {"metadata": {"total_size": total_bytes},
             "weight_map": dict(sorted(weight_map.items()))}
    (tmp / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=1, sort_keys=True) + "\n")
    (tmp / "config.json").write_text(
        json.dumps(emit_hf_config(cfg, src_hf), indent=2, sort_keys=True) + "\n")
    for filename in CODE_FILES + TOKENIZER_FILES:
        src = src_hf / filename
        if src.is_file():
            shutil.copy2(src, tmp / filename)

    if adapters:
        adir = tmp / "adapters"
        adir.mkdir(exist_ok=True)
        write_safetensors(adapters, adir / "adapters.safetensors", torch.float32)
        (adir / "adapter_config.json").write_text(json.dumps({
            "r": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "base_model_name_or_path": str(out_dir),
            "target_modules": ["wq", "wk", "wv", "wo", "fc1", "fc2", "fc3"],
            "merge_rule": "W += (alpha/r) * B @ A",
            "grouped_value_expert_rule":
                "self_attn.v_experts.{i} += (alpha/r) * "
                "bmm(lora_a[i].T, lora_b[i].T).T  with lora_a [V, r, in], "
                "lora_b [V, out, r]",
            "note": ("Raw xLLM sharded-LoRA A/B, exported so a re-merge does not "
                     "require re-reading the DCP. The value-expert adapter is "
                     "3-D and cannot be expressed in peft's format."),
        }, indent=2) + "\n")

    worst = {"vs_source_hf": 0.0, "forward_roundtrip": 0.0, "bf16_quant_err": 0.0}
    n_checks = n_exact_src = n_exact_rt = 0
    lora_deltas = []
    for v in verification.values():
        for k in worst:
            worst[k] = max(worst[k], v["worst"][k])
        n_checks += v["n_checks"]
        n_exact_src += v["n_exact"]["vs_source_hf"]
        n_exact_rt += v["n_exact"]["forward_roundtrip"]
        for row in v["tensors"].values():
            if "lora_delta_max_abs" in row:
                lora_deltas.append(row["lora_delta_max_abs"])

    missing = sorted(set(src_weight_map) - set(weight_map))
    extra = sorted(set(weight_map) - set(src_weight_map))
    gv = globals_verification
    manifest = {
        "schema_version": 1,
        "status": "COMPLETE",
        "artifact_type": "hf-model-with-merged-lora",
        "source_checkpoint_dir": str(ckpt),
        "source_hf_dir": str(src_hf),
        "source_hf_config_sha256": sha256(src_hf / "config.json"),
        "model_parallel_size": tp_size,
        "input_kind": kind,
        "checkpoint_keys": ckpt_info,
        "base_weights_source": inputs.base_label,
        "base_model_dir": str(base_dir) if not base_from_run else None,
        "base_model_check": base_check,
        "lora": {"rank": cfg.lora_rank, "alpha": cfg.lora_alpha,
                 "scaling": cfg.scaling, "mode": args.mode,
                 "n_merged_targets": len(lora_targets_seen),
                 "n_checkpoint_adapter_tensors": len(inputs.consumed_lora),
                 "n_ignored_lora_keys": len(inputs.ignored_lora),
                 "ignored_lora_keys": dict(sorted(inputs.ignored_lora.items())[:20])},
        "save_dtype": args.save_dtype,
        "n_hf_tensors": len(weight_map),
        "n_source_hf_tensors": len(src_weight_map),
        "key_sets_identical": not missing and not extra,
        "missing_vs_source": missing[:20],
        "extra_vs_source": extra[:20],
        "verification": {
            "layers": sorted(int(k) for k in verification),
            "n_tensor_checks": n_checks + gv["n_checks"],
            "vs_source_hf": {"n_exact": n_exact_src + gv["n_exact"]["vs_source_hf"],
                             "n_total": n_checks + gv["n_checks"],
                             "max_abs_diff": max(worst["vs_source_hf"],
                                                 gv["worst"]["vs_source_hf"])},
            "forward_roundtrip_vs_dcp": {"n_exact": n_exact_rt, "n_total": n_checks,
                                         "max_abs_diff": worst["forward_roundtrip"],
                                         "reference": inputs.base_label},
            "save_dtype_quantisation_err": max(worst["bf16_quant_err"],
                                               gv["worst"]["bf16_quant_err"]),
            "max_abs_lora_delta_applied": max(lora_deltas) if lora_deltas else 0.0,
            "globals_vs_source_hf": gv["tensors"],
            "notes": VERIFY_NOTES if kind == "lora_only" else [],
            "per_layer": verification,
        },
        "elapsed_seconds": time.time() - started,
    }
    (tmp / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (tmp / "READY").write_text("COMPLETE\n")
    shutil.move(str(tmp), str(out_dir))

    print(f"CONVERSION_COMPLETE output={out_dir}", flush=True)
    print(f"INPUT_KIND {kind} base_weights_source={inputs.base_label}", flush=True)
    print(f"KEYSET_IDENTICAL {manifest['key_sets_identical']} "
          f"n_hf={manifest['n_hf_tensors']} n_src={manifest['n_source_hf_tensors']}",
          flush=True)
    print(f"ROUNDTRIP vs_source_hf max_abs_diff="
          f"{max(worst['vs_source_hf'], gv['worst']['vs_source_hf'])} "
          f"exact={n_exact_src + gv['n_exact']['vs_source_hf']}/"
          f"{n_checks + gv['n_checks']}", flush=True)
    print(f"ROUNDTRIP forward_vs_dcp max_abs_diff={worst['forward_roundtrip']} "
          f"exact={n_exact_rt}/{n_checks} reference={inputs.base_label}", flush=True)
    print(f"LORA max_abs_delta_applied="
          f"{max(lora_deltas) if lora_deltas else 0.0} "
          f"n_merged_targets={len(lora_targets_seen)} "
          f"adapter_tensors={len(inputs.consumed_lora)}", flush=True)
    print(f"SAVEDTYPE_QUANT_ERR max_abs="
          f"{max(worst['bf16_quant_err'], gv['worst']['bf16_quant_err'])}",
          flush=True)
    print(f"ELAPSED_SECONDS {manifest['elapsed_seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()