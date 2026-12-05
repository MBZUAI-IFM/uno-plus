"""Inference-only AR-route capture and draft-only routing intervention.

The AR prepass is an offline oracle. Its time is recorded separately from the
verified pass; it is not a deployable decoder optimization.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from xllm.distributed import (
    get_data_parallel_rank,
    get_model_parallel_group,
    get_model_parallel_rank,
    get_model_parallel_world_size,
)
from xllm.modules.moe.router import TopKRouter


CURRENT = None
_ORIGINAL_FORWARD = TopKRouter.forward
_PATCHED = False
_BATCH_NO = 0


def _first_mismatch(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _router_forward(router, x, load_balancing_type=None):
    ctl = CURRENT
    if ctl is None or ctl.scope_data is None or id(router) not in ctl.router_info:
        return _ORIGINAL_FORWARD(router, x, load_balancing_type)
    info = ctl.router_info[id(router)]
    if ctl.phase == "capture" or ctl.mode == "trace":
        result = _ORIGINAL_FORWARD(router, x, load_balancing_type)
        natural = result[1]
        if ctl.phase == "capture":
            ctl.capture(info, natural)
        else:
            ctl.trace(info, natural)
        return result

    if load_balancing_type is not None:
        raise ValueError("router intervention is inference-only")
    logits = F.linear(x, router.weight).to(torch.float32)
    if get_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(logits, group=get_model_parallel_group())
    original_scores = (F.softmax(logits, dim=-1, dtype=torch.float32)
                       if router.score_func == "softmax" else torch.sigmoid(logits))
    if router.score_func not in ("softmax", "sigmoid"):
        raise ValueError(router.score_func)
    biased = original_scores + router.bias.to(original_scores) if router.bias is not None else original_scores
    natural = torch.topk(biased, router.topk, dim=-1)[1]
    chosen = ctl.choose(info, natural) if ctl.mode != "noop" else natural
    if ctl.scope_step == 1 and os.environ.get("ROUTER_ASSERT_TP") == "1":
        if not torch.equal(chosen[~ctl.scope_data[2]], natural[~ctl.scope_data[2]]):
            raise RuntimeError("intervention changed a clean verifier route")
        if get_model_parallel_world_size() > 1:
            active_draft = ctl.scope_data[2] & ctl.scope_data[3]
            routed = torch.where(active_draft[..., None], chosen, 0).long()
            low, high = routed.clone(), routed.clone()
            torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN,
                                         group=get_model_parallel_group())
            torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX,
                                         group=get_model_parallel_group())
            if not torch.equal(low, high):
                raise RuntimeError("tensor-parallel ranks disagree on selected expert IDs")
    if ctl.trace_enabled:
        ctl.trace(info, natural, chosen)
    scores = torch.gather(original_scores, -1, chosen)
    if router.topk > 1:
        scores = scores / scores.sum(dim=-1, keepdim=True)
    if router.scaling_factor:
        scores = scores * router.scaling_factor
    scores = scores.to(x)
    counts = torch.bincount(chosen.flatten(), minlength=router.num_experts)
    return scores, chosen, counts, None


def install():
    global _PATCHED
    if not _PATCHED:
        TopKRouter.forward = _router_forward
        _PATCHED = True


@contextmanager
def expert_profile_scope(model, enabled):
    """GPU module time for routed FFN experts and MoVA value projection."""
    ctl = CURRENT
    if not enabled or ctl is None or os.environ.get("ROUTER_PROFILE") != "1":
        yield
        return
    events = {"ffn": [], "mova": []}
    hooks = []
    starts = {}
    for name, module in model.named_modules():
        kind = ("ffn" if re.search(r"\.moe\.experts$", name) else
                "mova" if re.search(r"\.mova\.wv$", name) else None)
        if kind is None:
            continue
        def before(mod, args, kind=kind):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            starts[id(mod)] = event
        def after(mod, args, output, kind=kind):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events[kind].append((starts.pop(id(mod)), event))
        hooks.append(module.register_forward_pre_hook(before))
        hooks.append(module.register_forward_hook(after))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        torch.cuda.synchronize()
        ctl.profile_ms = {kind: sum(a.elapsed_time(b) for a, b in pairs)
                          for kind, pairs in events.items()}


@contextmanager
def forward_scope(rows, positions, lora_mask, real_mask, has_draft=False, step=None):
    ctl = CURRENT
    if ctl is None or rows is None:
        yield
        return
    previous = ctl.scope_data
    previous_has_draft = ctl.scope_has_draft
    previous_step = ctl.scope_step
    device = positions.device
    if real_mask is None:
        real_mask = torch.ones_like(positions, dtype=torch.bool)
    if lora_mask is None:
        lora_mask = torch.zeros_like(positions, dtype=torch.bool)
    ctl.scope_data = (
        torch.as_tensor(rows, dtype=torch.long, device=device),
        positions,
        lora_mask.to(dtype=torch.bool),
        real_mask.to(dtype=torch.bool),
    )
    ctl.scope_has_draft = has_draft
    ctl.scope_step = step
    try:
        yield
    finally:
        ctl.scope_data = previous
        ctl.scope_has_draft = previous_has_draft
        ctl.scope_step = previous_step


class Controller:
    def __init__(self, model, prompt_tokens, max_gen_len, mode, out_dir, batch_index):
        if mode not in {"record", "trace", "noop", "ffn", "mova", "both"}:
            raise ValueError(f"unknown router mode {mode}")
        self.mode = mode
        self.trace_enabled = mode == "trace" or os.environ.get("ROUTER_TRACE") == "1"
        self.phase = "capture"
        self.scope_data = None
        self.scope_has_draft = False
        self.scope_step = None
        self.profile_ms = None
        self.detail = []
        self.out_dir = Path(out_dir)
        self.batch_index = batch_index
        self.prompt_tokens = prompt_tokens or []
        self.prompt_ids = [hashlib.sha256(json.dumps(row).encode()).hexdigest()
                           for row in self.prompt_tokens]
        self.ar_out = None
        self.ar_margins = None
        self.prefix_live = torch.ones(max(len(self.prompt_tokens), 1),
                                      dtype=torch.bool, device="cuda")
        self.prefix_ok = [True] * len(self.prompt_tokens)
        self.prefix_mismatch = [None] * len(self.prompt_tokens)
        self.router_info = {}
        layers = set()
        kinds = set()
        for name, module in model.named_modules():
            if not isinstance(module, TopKRouter):
                continue
            match = re.search(
                r"(?:^|\.)layers\.(\d+)\.(?:_fsdp_wrapped_module\.)?(mova|moe)\.router$",
                name,
            )
            if match is None:
                continue
            layer, kind = int(match.group(1)), match.group(2)
            offset = 0 if kind == "moe" else 8
            if module.topk != (8 if kind == "moe" else 4):
                raise ValueError(f"unexpected router topk: {name}: {module.topk}")
            self.router_info[id(module)] = (layer, kind, offset, module.topk, module.num_experts)
            layers.add(layer)
            kinds.add((layer, kind))
        # The first three transformer layers are dense in this 48-layer model.
        # Only the remaining layers have both routed modules.
        if (not layers or len(kinds) != 2 * len(layers)
                or layers != set(range(min(layers), max(layers) + 1))
                or min(layers) != 3 or max(layers) != 47):
            raise RuntimeError(f"expected paired routers in layers 3..47, found {sorted(kinds)}")
        self.n_layers = max(layers) + 1
        max_pos = max((len(p) for p in self.prompt_tokens), default=1) + max_gen_len + 128
        # uint8 can hold expert IDs 0..99; 255 marks an uncaptured AR position.
        self.routes = torch.full(
            (max(len(self.prompt_tokens), 1), max_pos, self.n_layers, 12),
            255, dtype=torch.uint8, device="cuda",
        )
        self.counts = torch.zeros(
            (max(len(self.prompt_tokens), 1), self.n_layers, 2, 3),
            dtype=torch.int64, device="cuda",
        )
        self.union = torch.zeros(
            (max(len(self.prompt_tokens), 1), self.n_layers, 2, 4),
            dtype=torch.int64, device="cuda",
        )
        self.missing = torch.zeros((), dtype=torch.int64, device="cuda")
        self.skipped_after_mismatch = torch.zeros((), dtype=torch.int64, device="cuda")
        self.injected = torch.zeros((), dtype=torch.int64, device="cuda")
        self.changed = torch.zeros((), dtype=torch.int64, device="cuda")
        install()

    def _cache_path(self):
        root = os.environ.get("ROUTER_CACHE_DIR")
        if not root:
            raise ValueError("ROUTER_CACHE_DIR is required for route cache")
        return Path(root) / f"dp{get_data_parallel_rank()}-batch{self.batch_index}.pt"

    def save_cache(self, ar_out, ar_stats):
        if get_model_parallel_rank() != 0 or not self.prompt_tokens:
            return
        path = self._cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        payload = {
            "cache_id": os.environ["ROUTER_CACHE_ID"],
            "prompt_ids": self.prompt_ids,
            "ar_outputs": ar_out,
            "ar_margins": [s["_margins"] for s in ar_stats],
            "routes": self.routes.cpu(),
        }
        partial = path.with_suffix(f".pt.partial-{os.getpid()}")
        torch.save(payload, partial)
        partial.rename(path)

    def load_cache(self):
        if not self.prompt_tokens:
            return []
        payload = torch.load(self._cache_path(), map_location="cpu", weights_only=True)
        if payload["cache_id"] != os.environ["ROUTER_CACHE_ID"]:
            raise ValueError("AR route cache identity mismatch")
        if payload["prompt_ids"] != self.prompt_ids:
            raise ValueError("AR route cache prompt ordering mismatch")
        if payload["routes"].shape != self.routes.shape:
            raise ValueError("AR route cache tensor shape mismatch")
        self.routes = payload["routes"].to("cuda")
        self.ar_margins = payload.get("ar_margins")
        return payload["ar_outputs"]

    def set_ar_out(self, outputs):
        self.ar_out = outputs

    def check_tokens(self, row, start, tokens):
        if self.ar_out is None or not self.prefix_ok[row]:
            return
        reference = self.ar_out[row]
        for offset, token in enumerate(tokens):
            at = start + offset
            if at >= len(reference) or token != reference[at]:
                self.prefix_live[row] = False
                self.prefix_ok[row] = False
                self.prefix_mismatch[row] = at
                return

    def capture(self, info, indices):
        rows, positions, _, real = self.scope_data
        if rows.numel() == 0:
            return
        layer, _, offset, topk, _ = info
        active = real & (positions >= 0) & (positions < self.routes.shape[1])
        r = rows[:, None].expand_as(positions)[active]
        p = positions[active]
        self.routes[r, p, layer, offset:offset + topk] = indices[active].to(torch.uint8)

    def _oracle(self, info):
        rows, positions, lora, real = self.scope_data
        layer, _, offset, topk, _ = info
        safe_pos = positions.clamp(min=0, max=self.routes.shape[1] - 1)
        target = self.routes[rows[:, None], safe_pos, layer, offset:offset + topk].long()
        valid = (lora & real & self.prefix_live[rows[:, None]]
                 & (positions < self.routes.shape[1]) & (target != 255).all(-1))
        return target, valid

    def choose(self, info, natural):
        _, kind, _, _, _ = info
        requested_mode = "ffn" if kind == "moe" else kind
        if self.mode not in (requested_mode, "both"):
            return natural
        target, valid = self._oracle(info)
        rows, _, lora, real = self.scope_data
        prefix = self.prefix_live[rows[:, None]]
        self.missing += (lora & real & prefix & ~valid).sum()
        self.skipped_after_mismatch += (lora & real & ~prefix).sum()
        self.injected += valid.sum()
        self.changed += ((target != natural).any(-1) & valid).sum()
        return torch.where(valid[..., None], target, natural)

    def trace(self, info, natural, selected=None):
        rows, positions, lora, real = self.scope_data
        if not self.scope_has_draft:
            return
        layer, kind, _, topk, n_experts = info
        ki = 0 if kind == "moe" else 1
        target, valid = self._oracle(info)
        if os.environ.get("ROUTER_TRACE_DETAIL") == "1" and self.scope_step == 1:
            selected_ids = natural if selected is None else selected
            pos_l = positions.tolist()
            draft_l = lora.tolist()
            has_ar_l = ((target != 255).all(-1) & real).tolist()
            real_l = real.tolist()
            natural_l = natural.tolist()
            selected_l = selected_ids.tolist()
            target_l = target.tolist()
            for r, row in enumerate(rows.tolist()):
                active = [i for i, live in enumerate(real_l[r]) if live]
                self.detail.append({
                    "prompt_sha256": self.prompt_ids[row], "layer": layer,
                    "router_type": kind, "input_positions": [pos_l[r][i] for i in active],
                    "is_draft": [draft_l[r][i] for i in active],
                    "has_ar_route": [has_ar_l[r][i] for i in active],
                    "natural_topk": [natural_l[r][i] for i in active],
                    "selected_topk": [selected_l[r][i] for i in active],
                    "ar_topk": [target_l[r][i] if has_ar_l[r][i] else None for i in active],
                })
        intersection = (natural[..., :, None] == target[..., None, :]).any(-1).sum(-1)
        exact = (natural.sort(-1).values == target.sort(-1).values).all(-1)
        vals = torch.stack((valid.sum(-1), (intersection * valid).sum(-1),
                            (exact & valid).sum(-1)), -1)
        self.counts[:, layer, ki].index_add_(0, rows, vals)

        clean = real & ~lora
        draft = real & lora
        routes = natural if selected is None else selected
        flat = routes.reshape(routes.shape[0], -1)
        def visited(mask):
            z = torch.zeros((routes.shape[0], n_experts), dtype=torch.int32,
                            device=routes.device)
            z.scatter_add_(1, flat, mask[..., None].expand_as(routes).reshape(flat.shape).int())
            return z > 0
        a, b = visited(clean), visited(draft)
        unions = torch.stack((a.sum(-1), b.sum(-1), (a & b).sum(-1),
                              torch.ones_like(rows)), -1)
        self.union[:, layer, ki].index_add_(0, rows, unions)

    def finish(self, ar_out, out, stats, ar_seconds, verified_seconds):
        if get_model_parallel_rank() != 0 or not self.prompt_tokens:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"router-dp{get_data_parallel_rank()}.jsonl"
        counts = self.counts.cpu().tolist()
        unions = self.union.cpu().tolist()
        missing = int(self.missing.item())
        skipped = int(self.skipped_after_mismatch.item())
        injected = int(self.injected.item())
        changed = int(self.changed.item())
        if self.mode in {"ffn", "mova", "both"} and injected == 0:
            raise RuntimeError(f"{self.mode} oracle selected no draft routes")
        with path.open("a") as fp:
            for i, prompt_id in enumerate(self.prompt_ids):
                mismatch = _first_mismatch(ar_out[i], out[i])
                margin = (self.ar_margins[i][mismatch]
                          if self.ar_margins is not None and mismatch is not None
                          and mismatch < len(self.ar_margins[i]) else None)
                row = {
                    "prompt_sha256": prompt_id,
                    "dp_rank": get_data_parallel_rank(),
                    "batch_index": self.batch_index,
                    "mode": self.mode,
                    "ar_tokens": len(ar_out[i]),
                    "verified_tokens": len(out[i]),
                    "first_mismatch_vs_ar": mismatch,
                    "ar_margin_at_first_mismatch": margin,
                    "oracle_prefix_mismatch": self.prefix_mismatch[i],
                    "ar_prepass_seconds_batch": ar_seconds,
                    "verified_seconds_batch": verified_seconds,
                    "verified_forwards_batch_rank": max(s["nfe_seq"] for s in stats),
                    "draft_bs": stats[i]["draft_bs"],
                    "tok_to_stop": stats[i]["tok_to_stop"],
                    "nfe_to_stop": stats[i]["nfe_to_stop"],
                    "first_window": stats[i]["first_window"],
                    "router_overlap": counts[i],
                    "router_union": unions[i],
                    "missing_oracle_routes_batch": missing,
                    "skipped_routes_after_prefix_mismatch_batch": skipped,
                    "injected_draft_routes_batch": injected,
                    "changed_draft_routes_batch": changed,
                    "expert_module_ms_first_window_batch": self.profile_ms,
                }
                fp.write(json.dumps(row, sort_keys=True) + "\n")
        if self.detail:
            detail_path = self.out_dir / f"route-detail-dp{get_data_parallel_rank()}.jsonl"
            with detail_path.open("a") as fp:
                for row in self.detail:
                    fp.write(json.dumps(row, sort_keys=True) + "\n")


def start(model, prompt_tokens, max_gen_len, mode, out_dir):
    global CURRENT, _BATCH_NO
    if CURRENT is not None:
        raise RuntimeError("router controller already active")
    CURRENT = Controller(model, prompt_tokens, max_gen_len, mode, out_dir, _BATCH_NO)
    _BATCH_NO += 1
    return CURRENT


def stop():
    global CURRENT
    CURRENT = None
