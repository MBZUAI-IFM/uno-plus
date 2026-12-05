"""Opt-in switches that cut CPU launch overhead in the MoVA LoRA trainer.

All default off (historical behaviour). Read once at import; set them in the
environment of every rank (examples/mova-36b/train.sh passes them through).

MOVA_GROUPED_MM=1     Every grouped GEMM (routed experts, MoVA value experts and the
                      per-expert value LoRA) runs as one torch._grouped_mm kernel with
                      device-side offsets, instead of TE's per-group cuBLAS calls
                      (one launch per expert, plus split/unbind on the host). The
                      launcher also switches MOVA_LORA_GROUPED_BACKEND padded -> torch.
MOVA_FAST_PERMUTE=1   MoE/MoVA dispatch/combine permutations and sparse-LoRA row
                      selection get gather/index_copy backwards instead of
                      index_select's bf16 atomic index_add_; inverse permutation by
                      scatter instead of a second argsort.
MOVA_PROFILE_SCOPES=1 During a MOVA_TORCH_PROFILE_STEP capture, wrap every module
                      forward in a record_function("mova_scope:<Class>") so the trace can
                      be attributed per module (analysis/trace_attrib.py).
"""
import os


def _flag(name: str) -> bool:
    value = os.environ.get(name, "0").strip().lower()
    if value not in ("0", "1", "true", "false", ""):
        raise ValueError(f"{name} must be 0/1, got {value!r}")
    return value in ("1", "true")


GROUPED_MM = _flag("MOVA_GROUPED_MM")
FAST_PERMUTE = _flag("MOVA_FAST_PERMUTE")
PROFILE_SCOPES = _flag("MOVA_PROFILE_SCOPES")


def summary() -> str:
    return f"GROUPED_MM={int(GROUPED_MM)} FAST_PERMUTE={int(FAST_PERMUTE)} PROFILE_SCOPES={int(PROFILE_SCOPES)}"
