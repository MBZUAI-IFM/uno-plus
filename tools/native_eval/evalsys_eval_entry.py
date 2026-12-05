#!/usr/bin/env python3
"""`python -m eval`, with the MoVA trainer's LoRA patch applied first.

Why this wrapper exists
-----------------------
`train_mova_xllm_lora_sharded.py:101` does::

    import xllm.models.transformer as xllm_transformer
    from xllm.lora_sharded import apply_lora as apply_sharded_lora
    xllm_transformer.apply_lora = apply_sharded_lora

because `xllm/models/transformer.py:29` imports `apply_lora` from `xllm.lora`
(the *replicated* LoRA), while this checkpoint was trained with the TP-sharded
variant from `xllm/lora_sharded.py`.  `eval.py` never applies that patch, so
`eval.py --checkpoint_dir <mova lora ckpt>` builds the wrong adapter layout --
and with `model.lora_sparse_mask_compute = true` in the checkpoint config it
dies outright with::

    TypeError: apply_lora() got an unexpected keyword argument 'sparse_mask_compute'

Doing it here rather than editing `eval.py` or `xllm/models/transformer.py`
keeps the shared eval path untouched and guarantees the eval builds exactly the
module tree the checkpoint was written from.

Everything else is `eval.py` verbatim.
"""

from __future__ import annotations

import os
import sys

import xllm.models.transformer as xllm_transformer
from xllm.lora_sharded import apply_lora as apply_sharded_lora

xllm_transformer.apply_lora = apply_sharded_lora

# Side-effect import: registers `math500` in BaseTask.tasks so
# `--valid.tasks_str math500` resolves (xllm/eval/task/base.py:11).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalsys_math500_task  # noqa: E402,F401
# Chat-templated, strict-boxed tasks: math500c, math500c_s200, aime24c/25c/26c.
import evalsys_chat_tasks  # noqa: E402,F401
# Chat-templated code tasks (generation only; pass@1 scored offline): humanevalc, mbppc.
import evalsys_code_tasks  # noqa: E402,F401
# LoRA-only checkpoints (save_base_weights=false): base from base_model_dir + LoRA.
import evalsys_lora_only_reload  # noqa: E402,F401

# Degenerate generations can contain 10k+-digit numbers; the AIME extractor's
# int() then raises "Exceeds the limit (4300 digits)" on rank 0 only and the job
# hangs (job 2581132).  Lift the limit and score any scorer exception as wrong.
sys.set_int_max_str_digits(0)
for _cls in (evalsys_chat_tasks.MATH500ChatTask, evalsys_chat_tasks._AIMEChat):
    def _safe(fn):
        def evaluate(self, prediction, example):
            try:
                return fn(self, prediction, example)
            except Exception as e:  # noqa: BLE001
                print(f"EVALSYS scorer exception -> acc 0: {type(e).__name__}: {str(e)[:200]}", flush=True)
                out = {k: 0.0 for k in self.metrics}
                out.update(self._extra(prediction))
                return out
        return evaluate
    _cls.evaluate = _safe(_cls.evaluate)

# --------------------------------------------------------------------------
# Replicate the eval task across data-parallel ranks (EVALSYS_REPLICATE=1)
# --------------------------------------------------------------------------
# Why: `xllm/generation.py` exits its decode loop when *this rank's* sequences
# are done (`finished.all()` / `output_block_start >= end_pos`), but every
# layer forward issues FSDP all-gathers and TP all-reduces across the whole
# world.  `xllm/eval/runner.py:245-248` only pads the *number of batches*, not
# their length, so on a real task some data-parallel rank finishes its 8
# prompts after 10 min while another is still generating at 22 min.  The first
# to exit stops issuing collectives and the rest deadlock in FSDP's
# `_ALLGATHER_BASE` until the NCCL watchdog fires -- observed twice:
#   * 8 GPUs, BS=8: WorkNCCL(_ALLGATHER_BASE, NumelIn=80199680) timeout 600 s
#   * 8 GPUs, BS=32: only rank 0 generates; the padding ranks block in
#     avg_dist_dict's ALLREDUCE(NumelIn=1) for the full generation
# Both fail *after* a correct generation, so the scores are lost.
#
# The fix is to make every data-parallel rank evaluate the *same* examples, so
# they execute the same number of forwards.  They then agree numerically, and
# the all-reduces in `avg_dist_dict`/`reduce_scalar` are idempotent.  Cost is
# dp-fold redundant compute; wall time is unchanged.
#
# It is NOT enough to make each rank's batch the same *length*: the FSDP device
# mesh is (shard=dp, replicate=1, mp) (xllm/models/build.py:55), so a shard
# group spans several model-parallel groups and a single early-exiting rank
# hangs every other rank in `_ALLGATHER_BASE`.  Only rank 0 of each mp group
# writes output (xllm/eval/utils.py:405).
#
# dp=1 is NOT an alternative: `xllm/models/build.py:67` sets
# `use_orig_params` from `lora_rank`, but with a 1-sized FSDP shard mesh each
# rank materialises all 36 B parameters in FP32 (~144 GB) and OOMs a 141 GB H200.
if os.environ.get("EVALSYS_REPLICATE", "1") == "1":
    import eval as _eval
    import xllm.eval.runner as _runner

    _eval.get_data_parallel_rank = lambda: 0
    _eval.get_data_parallel_world_size = lambda: 1
    _runner.get_data_parallel_rank = lambda: 0
    _runner.get_data_parallel_world_size = lambda: 1
    # Fail loudly if the patch did not bind: eval.py does
    # `from xllm.distributed import get_data_parallel_rank`, so the name lives in
    # the *eval* module's namespace and patching xllm.distributed alone is a
    # no-op (it silently gave dp-sharded, desynced eval before).
    assert _eval.get_data_parallel_world_size() == 1, "replication patch failed"
    # With replication every dp replica believes it is dp rank 0, so all of
    # them append to eval_results/<task>/0.jsonl (4x duplicate rows) and all
    # os.remove() it at the end of xllm/eval/utils.py:gather_and_save_data;
    # the losers raise FileNotFoundError *before* results.json is written
    # (observed: job 2580460).  Only the real dp rank 0 writes samples, and the
    # final remove of an already-removed shard is tolerated.  Both barriers in
    # gather_and_save_data run before the remove, so collectives stay matched.
    import xllm.distributed as _xd
    _orig_save_cur_data = _runner.save_cur_data
    _orig_gather = _runner.gather_and_save_data

    def _save_cur_data_rank0(*a, **k):
        if _xd.get_data_parallel_rank() == 0:
            return _orig_save_cur_data(*a, **k)

    def _gather_tolerant(*a, **k):
        try:
            return _orig_gather(*a, **k)
        except FileNotFoundError as e:
            print(f"EVALSYS gather: ignoring replica race: {e}", flush=True)

    _runner.save_cur_data = _save_cur_data_rank0
    _runner.gather_and_save_data = _gather_tolerant
    print("EVALSYS_REPLICATE on: every dp rank evaluates the full task "
          f"(world_size={_eval.get_data_parallel_world_size()})", flush=True)

from eval import EvalConf, main  # noqa: E402
from xllm.configuration import cfg_from_cli  # noqa: E402


def _draft_block_size(ckpt_dir: str) -> int:
    """Training block size at this checkpoint's step (staged 2/4/8 schedule)."""
    import json
    import re
    from trainers.mova.train_mova_xllm_lora_sharded import select_training_block_size
    from types import SimpleNamespace
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    saved = cfg.get("blockdiff", cfg.get("idlm"))  # "idlm" = pre-rename checkpoints
    if saved is None:
        raise KeyError(f"{ckpt_dir}/config.json has no blockdiff/idlm section")
    blockdiff = SimpleNamespace(**saved)
    m = re.search(r"checkpoint_(\d+)", os.path.basename(os.path.normpath(ckpt_dir)))
    if not m or not getattr(blockdiff, "block_size_choices", ""):
        return int(getattr(blockdiff, "block_size", 2))
    # checkpoint_N is saved after N optimizer steps -> the block size used for step N-1
    return select_training_block_size(blockdiff, max(int(m.group(1)) - 1, 0),
                                      total_steps=int(cfg["steps"]))


def entry() -> None:
    if "--checkpoint_dir" not in sys.argv:
        raise SystemExit("usage: -m evalsys_eval_entry --checkpoint_dir ... --dump_dir ...")
    if os.environ.get("EVALSYS_DECODE_MODE"):
        ckpt = sys.argv[sys.argv.index("--checkpoint_dir") + 1]
        if not os.environ.get("EVALSYS_DRAFT_BS"):
            try:
                os.environ["EVALSYS_DRAFT_BS"] = str(_draft_block_size(ckpt))
            except Exception as e:  # base control has no blockdiff schedule
                print(f"EVALSYS draft bs fallback 2 ({e})", flush=True)
                os.environ["EVALSYS_DRAFT_BS"] = "2"
        import evalsys_masked_generate
        evalsys_masked_generate.install()
        print(f"EVALSYS_MASKED_DECODE mode={os.environ['EVALSYS_DECODE_MODE']} "
              f"bs={os.environ['EVALSYS_DRAFT_BS']}", flush=True)
    cfg = cfg_from_cli(schema=EvalConf)
    print(f"EVALSYS_PATCHED apply_lora={xllm_transformer.apply_lora.__module__}",
          flush=True)
    main(cfg)


if __name__ == "__main__":
    entry()
