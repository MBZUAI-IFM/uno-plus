#!/usr/bin/env python3
"""LoRA-draft-masked block-diffusion decoder for MoVA LoRA checkpoints.

Why: training (train_mova_xllm_lora_sharded.py build_compact_batch / l.917)
applies LoRA ONLY to the noisy draft block (lora_mask: prompt=0, noisy=1,
clean=0) and the TV teacher is the base.  xllm/generation.py runs LoRA on every
position (prefill + committed KV) -> off-distribution junk.  Separately,
TransformerMoVABlock / MOVAttention never forward `discard_kv_length` to
_InnerAttention, so xllm's Jacobi decoder silently keeps rejected-guess KV for
MoVA.  This decoder manages the KV cache itself and never relies on that.

How training conditions a draft block (hybrid_flash_flex_attention, full-noise
[noisy | clean] layout, make_block_diff_mask_mod):
  * noisy token at offset q in block b sees clean tokens of blocks < b and noisy
    tokens of block b with offset <= q (causal inside the block); LoRA ON.
  * clean tokens are causal over clean tokens only; LoRA OFF (== base).
  * noisy tokens are fresh uniform random ids in [0, tokenizer.vocab_size).
  * noisy position p shares position_id with clean p and is trained (TV) to
    match the base's logits at clean p, i.e. next-token for p+1.  So a block
    starting at s (clean context [0, s)) drafts tokens s+1 .. s+bs; token s is
    the base's own next token from position s-1.

Decode step (one fused forward, per-position lora_mask, explicit attention mask):
  window = [clean slots: g, d_1..d_k (LoRA off)] + [noisy branches (LoRA on)]
  * clean slot j holds the token at position c+j, attends valid cache + clean <= j.
  * noisy branch m (positions c+m+1 .. c+m+bs) attends valid cache + clean
    slots <= m + its own block causally == training's draft block whose clean
    context ends at c+m.
  modes:
    verified   : base checks d_j against its argmax at slot j-1; accept the
                 longest matching prefix m; bonus g' = base argmax at slot m;
                 next drafts from branch m (one branch per possible m, so every
                 forward emits 1+m tokens and a fresh valid draft). Output ==
                 base greedy.
    unverified : all clean slots are committed (m = k); only branch k exists.
                 Emits 1 (base) + bs (draft) tokens per forward.
    ar         : base greedy, one token per forward, LoRA fully off (reference).
    diag       : run ar + verified + unverified on the batch, log agreement,
                 return verified.
KV hygiene: only clean slots of *accepted* tokens become valid cache entries; all
noisy-slot and rejected KV stays masked forever and is dropped by compaction.
Clean tokens never attend to noisy slots and carry lora_mask=0, so committed KV
is exactly base KV.

Selected by env: EVALSYS_DECODE_MODE, EVALSYS_DRAFT_BS (block size), EVALSYS_NOISE_SEED.
"""

from __future__ import annotations

import os
import sys
import time
import hashlib
from logging import getLogger
from pathlib import Path
from typing import List, Optional

# router_control lives next to this file; make the bare import below work no
# matter which directory the eval job was launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import xllm.modules.multihead_attention as _mha
from xllm.modules.rotary_positional_embedding import apply_rotary_embeddings
from xllm.modules.model_parallel import gather_from_model_parallel_region
from xllm.models import init_cache
from xllm.lora import disable_lora

logger = getLogger()

_STATE = {"active": False, "kmax": 0}
# EVALSYS_STOP_IMEND=1: also end a sequence at <|ifm|im_end|> (the chat end-of-turn token).
_STOP_IMEND = os.environ.get("EVALSYS_STOP_IMEND", "0") == "1"
LAST_STATS: List[dict] = []

# --------------------------------------------------------------------------
# Patched inner attention: preallocated per-row KV buffer + explicit bool mask.
# --------------------------------------------------------------------------
_orig_inner_forward = _mha._InnerAttention.forward


def _masked_inner_forward(self, xq, xk, xv, freqs_cis, attn_mask, segments,
                          deterministic=True, cache=None, discard_kv_length=0,
                          block_mask=None):
    if not _STATE["active"]:
        return _orig_inner_forward(self, xq, xk, xv, freqs_cis, attn_mask, segments,
                                   deterministic, cache, discard_kv_length=discard_kv_length,
                                   block_mask=block_mask)
    bs, slen, _ = xq.shape
    xq = xq.view(bs, slen, self.n_heads, self.head_dim)
    xk = xk.view(bs, slen, self.n_kv_heads, self.head_dim)
    xv = xv.view(bs, slen, self.n_kv_heads, self.head_dim)
    if self.rope_head_dim == self.head_dim:
        xq, xk = apply_rotary_embeddings(xq, xk, freqs_cis=freqs_cis, backward=False)
    elif self.rope_head_dim > 0:
        r = self.rope_head_dim
        xq_r, xq_n = torch.split(xq, [r, self.head_dim - r], dim=-1)
        xk_r, xk_n = torch.split(xk, [r, self.head_dim - r], dim=-1)
        xq_r, xk_r = apply_rotary_embeddings(xq_r, xk_r, freqs_cis=freqs_cis, backward=False)
        xq = torch.cat([xq_r, xq_n], dim=-1)
        xk = torch.cat([xk_r, xk_n], dim=-1)
    k_buf, v_buf, count = cache
    if k_buf is None:
        k_buf = xk.new_zeros(bs, _STATE["kmax"], self.n_kv_heads, self.head_dim)
        v_buf = xv.new_zeros(bs, _STATE["kmax"], self.n_kv_heads, self.head_dim)
    k_buf[:, count:count + slen] = xk
    v_buf[:, count:count + slen] = xv
    K = count + slen
    assert attn_mask.shape[-1] == K, (attn_mask.shape, K)
    # Explicit GQA attention. NOT F.scaled_dot_product_attention: with a per-row
    # bool mask [B,1,Q,K] its fused kernel gave wrong results for padded rows
    # (B=1 matched the flash reference exactly, batched padded rows did not).
    rep = self.n_heads // self.n_kv_heads
    k = k_buf[:, :K].permute(0, 2, 1, 3)                                                  # b g k d
    v = v_buf[:, :K].permute(0, 2, 1, 3)
    outs = []
    QC = 256  # query chunk: bounds the fp32 score tensor during long prefills (OOM on MBPP, jobs 2585071/2585072)
    for q0 in range(0, slen, QC):
        q1 = min(slen, q0 + QC)
        ql = q1 - q0
        q = xq[:, q0:q1].reshape(bs, ql, self.n_kv_heads, rep, self.head_dim).permute(0, 2, 3, 1, 4)
        sc = torch.matmul(q.reshape(bs, self.n_kv_heads, rep * ql, self.head_dim),
                          k.transpose(-1, -2)).view(bs, self.n_kv_heads, rep, ql, K).float()
        sc = sc * self.scale
        sc = sc.masked_fill(~attn_mask[:, :, q0:q1].reshape(bs, 1, 1, ql, K), float("-inf"))
        pr = torch.softmax(sc, dim=-1).to(v.dtype).view(bs, self.n_kv_heads, rep * ql, K)
        del sc
        o = torch.matmul(pr, v).view(bs, self.n_kv_heads, rep, ql, self.head_dim)
        outs.append(o.permute(0, 3, 1, 2, 4).reshape(bs, ql, -1))
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
    return out, (k_buf, v_buf, K)


_mha._InnerAttention.forward = _masked_inner_forward


# --------------------------------------------------------------------------
def _world_max(x: int) -> int:
    if not torch.distributed.is_initialized():
        return x
    t = torch.tensor([x], device="cuda", dtype=torch.long)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return int(t.item())


def _fwd(model, tokens, pos, mask, cache, lora, hidden_rows=None,
         route_rows=None, route_real=None, route_step=None):
    """One forward.  lora: bool [B, W] or None (=> LoRA disabled)."""
    from contextlib import nullcontext
    has_lora = lora is not None and bool(lora.any())
    try:
        import router_control
        scope = router_control.forward_scope(route_rows, pos, lora, route_real,
                                            has_lora, route_step)
    except ImportError:
        scope = nullcontext()
    with scope:
        if not has_lora:
            with disable_lora(model):
                return _fwd_inner(model, tokens, pos, mask, cache, None, hidden_rows)
        return _fwd_inner(model, tokens, pos, mask, cache, lora, hidden_rows)


def _fwd_inner(model, tokens, pos, mask, cache, lora, hidden_rows):
    if hidden_rows is None:
        logits, _, new_cache = model(tokens, False, cache=cache, position_ids=pos,
                                     attention_mask=mask, lora_mask=lora)
        cache[:] = new_cache  # FSDP input casting copies the list; adopt the returned one
        return gather_from_model_parallel_region(logits.contiguous())
    h, _, new_cache = model(tokens, False, cache=cache, position_ids=pos, attention_mask=mask,
                            lora_mask=lora, return_hidden_states=True)
    cache[:] = new_cache
    out_layer = model.module.output if hasattr(model, "module") else model.output
    rows = h[torch.arange(h.shape[0], device=h.device), hidden_rows]  # B x D
    logits = out_layer(rows.unsqueeze(1), None)
    return gather_from_model_parallel_region(logits.contiguous())  # B x 1 x V


def _select_rows(cache, keep: torch.Tensor):
    for i, (k, v, c) in enumerate(cache):
        if k is not None:
            cache[i] = (k.index_select(0, keep), v.index_select(0, keep), c)


def _compact(cache, valid: torch.Tensor, count: int):
    """Move each row's valid slots to the front. Returns (new_valid, new_count)."""
    B = valid.shape[0]
    nvalid = valid[:, :count].sum(1)
    newc = int(nvalid.max().item())
    # stable order: valid slots first, keep their relative order
    key = (~valid[:, :count]).to(torch.int8)
    order = torch.sort(key, dim=1, stable=True).indices[:, :newc]  # B x newc
    for i, (k, v, c) in enumerate(cache):
        if k is None:
            continue
        idx = order[:, :, None, None].expand(B, newc, k.shape[2], k.shape[3])
        k[:, :newc] = torch.gather(k[:, :count], 1, idx)
        v[:, :newc] = torch.gather(v[:, :count], 1, idx)
        cache[i] = (k, v, newc)
    new_valid = torch.zeros_like(valid)
    new_valid[:, :newc] = torch.arange(newc, device=valid.device)[None] < nvalid[:, None]
    return new_valid, newc


def _decode(model, tokenizer, prompt_tokens: Optional[List[List[int]]], max_gen_len: int,
            mode: str, bs: int, seed: int):
    """Returns (outputs, stats).  Participates in forwards until every rank is done."""
    nolora = mode == "verified_nolora"
    import router_control
    route_ctl = router_control.CURRENT
    if nolora:
        mode = "verified"
    margins = [[] for _ in range(0 if prompt_tokens is None else len(prompt_tokens))]
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    V = tokenizer.vocab_size
    eos = tokenizer.eos_id
    B = 0 if prompt_tokens is None else len(prompt_tokens)

    if mode == "ar":
        C, G = 1, 0
    elif mode in ("verified", "verified_nolora"):
        C, G = bs + 1, bs + 1
    elif mode == "unverified":
        C, G = bs + 1, 1
    else:
        raise ValueError(mode)
    W = C + G * bs

    # ---- static window layout -------------------------------------------
    slot_is_clean = torch.zeros(W, dtype=torch.bool, device=dev)
    slot_is_clean[:C] = True
    slot_j = torch.arange(W, device=dev).clamp(max=C - 1)            # clean index
    slot_g = ((torch.arange(W, device=dev) - C).clamp(min=0) // max(bs, 1))  # noisy group
    slot_k = ((torch.arange(W, device=dev) - C).clamp(min=0) % max(bs, 1))   # offset in block
    ar_w = torch.arange(W, device=dev)

    Pmax = _world_max(max((len(t) for t in prompt_tokens), default=1) if B else 1)
    _STATE["kmax"] = Pmax + max_gen_len + min(64 * W, 2048) + 2 * W  # margin cap: bs8 W=81

    outs: List[List[int]] = [[] for _ in range(B)]
    first_windows = [None] * B
    nfe = [1] * B
    acc_sum = [0] * B
    acc_n = [0] * B
    acc_hist = [[0] * (bs + 1) for _ in range(B)]
    done = [False] * B
    stop_ids = {eos}
    try:
        _im = tokenizer._tokenizer.convert_tokens_to_ids("<|ifm|im_end|>")
        if isinstance(_im, int) and _im >= 0:
            stop_ids.add(_im)
    except Exception:  # noqa: BLE001
        pass
    nfe_stop = [None] * B   # forwards (incl. prefill) when the first EOS/<|ifm|im_end|> was committed
    tok_stop = [None] * B
    t0 = time.time()

    # ---------------- prefill ----------------
    cache = init_cache(model)
    if B:
        P = torch.tensor([len(t) for t in prompt_tokens], device=dev)
        toks = torch.zeros(B, Pmax, dtype=torch.long, device=dev)
        for i, t in enumerate(prompt_tokens):
            toks[i, :len(t)] = torch.tensor(t, device=dev)
        real = torch.arange(Pmax, device=dev)[None] < P[:, None]   # B x Pmax
        causal = torch.ones(Pmax, Pmax, dtype=torch.bool, device=dev).tril()
        m = causal[None] & real[:, None, :] & real[:, :, None]
        m = m | torch.eye(Pmax, dtype=torch.bool, device=dev)[None]
        pos = torch.arange(Pmax, device=dev)[None].expand(B, Pmax).contiguous()
        logits = _fwd(model, toks, pos, m[:, None], cache, None,
                      hidden_rows=P - 1, route_rows=list(range(B)), route_real=real)
        g0 = logits[:, 0].argmax(-1)
        if mode == "ar":
            t2 = logits[:, 0].float().topk(2, dim=-1).values
            for i, mg in enumerate((t2[:, 0] - t2[:, 1]).tolist()):
                margins[i].append(mg)
        valid = torch.zeros(B, _STATE["kmax"], dtype=torch.bool, device=dev)
        valid[:, :Pmax] = real
        count = Pmax
        c = P.clone()                                    # cached prefix length
        win = torch.zeros(B, C, dtype=torch.long, device=dev)
        win[:, 0] = g0
        n = torch.ones(B, dtype=torch.long, device=dev)  # clean tokens in window
        for i, g in enumerate(g0.tolist()):
            outs[i].append(g)
            if route_ctl is not None and route_ctl.phase == "evaluate":
                route_ctl.check_tokens(i, 0, [g])
            if g == eos or max_gen_len <= 1:
                done[i] = True
        rows = [i for i in range(B) if not done[i]]      # active original indices
        keep = torch.tensor(rows, device=dev, dtype=torch.long)
        if len(rows) < B:
            _select_rows(cache, keep)
            valid, c, win, n = valid[keep], c[keep], win[keep], n[keep]
    else:
        # dummy prefill to match collectives
        _STATE["kmax"] = 4 * W
        tk = torch.zeros(1, 1, dtype=torch.long, device=dev)
        _fwd(model, tk, tk, torch.ones(1, 1, 1, 1, dtype=torch.bool, device=dev), cache, None,
             hidden_rows=torch.zeros(1, dtype=torch.long, device=dev))
        rows = []

    steps = 0
    while _world_max(len(rows)) > 0:
        steps += 1
        if not rows:  # this rank is idle: dummy forward to keep FSDP collectives matched
            dc = init_cache(model)
            _STATE["kmax"] = W
            tk = torch.zeros(1, W, dtype=torch.long, device=dev)
            mk = torch.ones(W, W, dtype=torch.bool, device=dev).tril()[None, None]
            lm = (~slot_is_clean)[None] if G else None
            _fwd(model, tk, ar_w[None], mk, dc, lm)
            continue
        Ba = len(rows)
        if count + W > _STATE["kmax"]:
            valid, count = _compact(cache, valid, count)
        # ---- per-row window ----
        if mode == "verified":
            branch = slot_g[None].expand(Ba, W)                       # m(g) = g
        else:
            branch = (n - 1)[:, None].expand(Ba, W)                   # m = n-1
        clean_real = slot_is_clean[None] & (slot_j[None] < n[:, None])
        noisy_real = (~slot_is_clean)[None] & (branch <= (n - 1)[:, None])
        real = clean_real | noisy_real
        # positions
        pos = torch.where(slot_is_clean[None], c[:, None] + slot_j[None],
                          c[:, None] + branch + 1 + slot_k[None])
        pos = torch.where(real, pos, c[:, None])
        # tokens
        noise = torch.randint(0, V, (Ba, W), device=dev, generator=gen)
        tok = torch.where(slot_is_clean[None], win.gather(1, slot_j[None].expand(Ba, W)), noise)
        tok = torch.where(real, tok, torch.zeros_like(tok))
        lora = noisy_real if (G and not nolora) else None
        # window-internal mask  [Ba, Wq, Wk]
        q_clean = slot_is_clean[:, None]
        k_clean = slot_is_clean[None, :]
        cc = q_clean & k_clean & (slot_j[None, :] <= slot_j[:, None])
        nn_ = (~q_clean) & (~k_clean) & (slot_g[:, None] == slot_g[None, :]) & \
              (slot_k[None, :] <= slot_k[:, None])
        wm = (cc | nn_)[None].expand(Ba, W, W)
        nc = (~q_clean)[None] & k_clean[None] & \
             (slot_j[None, None, :] <= branch[:, :, None])               # noisy->clean
        wm = (wm | nc) & real[:, :, None] & real[:, None, :]
        wm = wm | torch.eye(W, dtype=torch.bool, device=dev)[None]
        cm = valid[:, None, :count] & real[:, :, None]
        mask = torch.cat([cm, wm], dim=2)[:, None]                        # Ba x 1 x W x K
        if mode == "verified" and steps == 1:
            # All arms start from the same inputs; this fingerprint makes the
            # first fixed-input block directly comparable across runs.
            for r, original_row in enumerate(rows):
                digest = hashlib.sha256()
                lora_row = lora[r] if lora is not None else torch.zeros_like(real[r])
                for tensor in (tok[r], pos[r], real[r], lora_row, mask[r]):
                    digest.update(tensor.contiguous().cpu().numpy().tobytes())
                first_windows[original_row] = {"input_sha256": digest.hexdigest()}
        import router_control
        with router_control.expert_profile_scope(model, mode == "verified" and steps == 1):
            logits = _fwd(model, tok, pos, mask, cache, lora,
                          route_rows=rows, route_real=real, route_step=steps)
        A = logits.argmax(-1)                                             # Ba x W
        if mode == "ar":
            t2 = logits[:, 0].float().topk(2, dim=-1).values
            for r, mg in enumerate((t2[:, 0] - t2[:, 1]).tolist()):
                margins[rows[r]].append(mg)
        # ---- accept ----
        if mode == "verified":
            match = (A[:, :C - 1] == win[:, 1:]) & (torch.arange(1, C, device=dev)[None] < n[:, None])
            mm = match.int().cumprod(1).sum(1)
        else:
            mm = n - 1
        if mode == "verified" and steps == 1:
            clean_argmax = A[:, :C].tolist()
            for r, original_row in enumerate(rows):
                first_windows[original_row]["clean_argmax"] = clean_argmax[r]
                first_windows[original_row]["accepted_drafts"] = int(mm[r])
        gnew = A.gather(1, mm[:, None])[:, 0]
        if G:
            grp = mm if mode == "verified" else torch.zeros_like(mm)
            didx = C + grp[:, None] * bs + torch.arange(bs, device=dev)[None]
            drafts = A.gather(1, didx)
        accepted_slots = (count + torch.arange(C, device=dev))[None].expand(Ba, C).contiguous()
        acc_mask = torch.arange(C, device=dev)[None] <= mm[:, None]
        valid.scatter_(1, accepted_slots, acc_mask | valid.gather(1, accepted_slots))
        count += W
        c = c + mm + 1
        win = torch.zeros_like(win)
        win[:, 0] = gnew
        if G:
            win[:, 1:] = drafts
            n = torch.full_like(n, C)
        else:
            n = torch.ones_like(n)
        # ---- bookkeeping (CPU) ----
        mm_l, g_l = mm.tolist(), gnew.tolist()
        old_win = tok[:, :C].tolist()
        d_l = drafts.tolist() if G else None
        newly_done = []
        for r, i in enumerate(rows):
            nfe[i] += 1
            if mode == "verified":
                new = old_win[r][1:1 + mm_l[r]] + [g_l[r]]
                acc_sum[i] += mm_l[r]
                acc_n[i] += 1
                if mm_l[r] <= bs:
                    acc_hist[i][mm_l[r]] += 1
            elif mode == "unverified":
                new = [g_l[r]] + d_l[r]
            else:
                new = [g_l[r]]
            o = outs[i]
            old_len = len(o)
            for t in new:
                o.append(t)
                if nfe_stop[i] is None and t in stop_ids:
                    nfe_stop[i], tok_stop[i] = nfe[i], len(o)
                if t == eos or len(o) >= max_gen_len or (_STOP_IMEND and t in stop_ids):
                    done[i] = True
                    break
            if route_ctl is not None and route_ctl.phase == "evaluate":
                route_ctl.check_tokens(i, old_len, o[old_len:])
            if done[i]:
                newly_done.append(r)
        if newly_done:
            keep_r = [r for r in range(len(rows)) if r not in set(newly_done)]
            rows = [rows[r] for r in keep_r]
            kt = torch.tensor(keep_r, device=dev, dtype=torch.long)
            _select_rows(cache, kt)
            valid, c, win, n = valid[kt], c[kt], win[kt], n[kt]
    for i in range(len(cache)):
        cache[i] = (None, None, 0)
    stats = []
    for i in range(B):
        o = outs[i]
        ntok = (o.index(eos) + 1) if eos in o else len(o)
        stats.append({
            "decode_mode": mode, "draft_bs": bs, "nfe_seq": nfe[i],
            "tok_per_fwd": ntok / nfe[i],
            "mean_accepted_drafts": (acc_sum[i] / acc_n[i]) if acc_n[i] else 0.0,
            "acc_hist": acc_hist[i] if mode == "verified" else None,
            "nfe_to_stop": nfe_stop[i] if nfe_stop[i] is not None else nfe[i],
            "tok_to_stop": tok_stop[i] if tok_stop[i] is not None else min(len(o), max_gen_len),
            "first_window": first_windows[i],
        })
        if mode == "ar":
            stats[-1]["_margins"] = margins[i]
    logger.info(f"MASKED_DECODE mode={mode} bs={bs} B={B} steps={steps} "
                f"time={time.time() - t0:.1f}s mean_tpf="
                f"{(sum(s['tok_per_fwd'] for s in stats) / max(B, 1)):.3f}")
    return outs, stats


def _debug(model, tokenizer, prompt_tokens, bs, seed):
    """Batched masked AR vs B=1 masked AR vs no-cache flash greedy (16 tokens)."""
    N = 16
    if prompt_tokens is None:
        # keep collectives matched: same number of forwards as a real rank
        _STATE["active"] = True
        _decode(model, tokenizer, None, N, "ar", bs, seed)
        for r in range(3):
            _decode(model, tokenizer, None, N, "ar", bs, seed)
        _STATE["active"] = False
        for r in range(3):
            for _ in range(N):
                model(torch.zeros(1, 8, dtype=torch.long, device="cuda"), False)
        return
    rows = list(range(min(3, len(prompt_tokens))))
    logger.info(f"DEBUG prompt lens={[len(t) for t in prompt_tokens]}")
    _STATE["active"] = True
    batch_out, _ = _decode(model, tokenizer, prompt_tokens, N, "ar", bs, seed)
    single = [_decode(model, tokenizer, [prompt_tokens[r]], N, "ar", bs, seed)[0][0] for r in rows]
    _STATE["active"] = False
    with disable_lora(model):
        for r in rows:
            t = torch.tensor(prompt_tokens[r], device="cuda")[None]
            ref = []
            for _ in range(N):
                lg, _, _ = model(t, False)
                lg = gather_from_model_parallel_region(lg[:, -1:].contiguous())
                nx = lg[0, -1].argmax().item()
                ref.append(nx)
                t = torch.cat([t, torch.tensor([[nx]], device="cuda")], 1)
            logger.info(f"DEBUG row={r} batch ={batch_out[r]}")
            logger.info(f"DEBUG row={r} single={single[r]}")
            logger.info(f"DEBUG row={r} flashref={ref}")
            logger.info(f"DEBUG row={r} text_ref={tokenizer.decode(ref)!r} text_batch={tokenizer.decode(batch_out[r])!r}")
    for r in range(len(rows), 3):  # match forward counts across ranks
        _STATE["active"] = True
        _decode(model, tokenizer, None, N, "ar", bs, seed)
        _STATE["active"] = False
        for _ in range(N):
            model(torch.zeros(1, 8, dtype=torch.long, device="cuda"), False)


def _leak_probe(model, tokenizer, prompt_tokens, bs):
    """Same window, lora on noisy rows vs LoRA fully off: which module's CLEAN-row output differs?"""
    dev = torch.device("cuda")
    B = len(prompt_tokens)
    P = torch.tensor([len(t) for t in prompt_tokens], device=dev)
    Pmax = int(P.max())
    _STATE["kmax"] = Pmax + 64
    cache = init_cache(model)
    toks = torch.zeros(B, Pmax, dtype=torch.long, device=dev)
    for i, t in enumerate(prompt_tokens):
        toks[i, :len(t)] = torch.tensor(t, device=dev)
    real = torch.arange(Pmax, device=dev)[None] < P[:, None]
    m = torch.ones(Pmax, Pmax, dtype=torch.bool, device=dev).tril()[None] & real[:, None, :] & real[:, :, None]
    m = m | torch.eye(Pmax, dtype=torch.bool, device=dev)[None]
    pos = torch.arange(Pmax, device=dev)[None].expand(B, Pmax).contiguous()
    _fwd(model, toks, pos, m[:, None], cache, None, hidden_rows=P - 1)
    saved = list(cache)
    C = 3
    W = C + bs
    g = torch.Generator(device=dev); g.manual_seed(7)
    tok = torch.randint(0, tokenizer.vocab_size, (B, W), device=dev, generator=g)
    posw = P[:, None] + torch.arange(W, device=dev)[None]
    posw[:, C:] = P[:, None] + C + torch.arange(bs, device=dev)[None]
    wm = torch.ones(W, W, dtype=torch.bool, device=dev).tril()  # causal: noisy sees all clean; clean never sees noisy
    cm = real[:, None, :].expand(B, W, Pmax)
    mask = torch.cat([cm, wm[None].expand(B, W, W)], 2)[:, None]
    lora = torch.zeros(B, W, dtype=torch.bool, device=dev); lora[:, C:] = True
    rec = {}
    order = []
    def mk(name):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(o) and o.dim() >= 2 and o.shape[0] == B and o.shape[1] == W:
                if name not in rec:
                    order.append(name)
                rec.setdefault(name, []).append(o[:, :C].float().clone())
        return hook
    hs = [mod.register_forward_hook(mk(n)) for n, mod in model.named_modules() if n]
    lg_on = _fwd(model, tok, posw, mask, cache, lora)
    cache[:] = saved
    lg_off = _fwd(model, tok, posw, mask, cache, None)
    cache[:] = saved
    for h in hs:
        h.remove()
    d = (lg_on[:, :C].float() - lg_off[:, :C].float()).abs().max().item()
    dn = (lg_on[:, C:].float() - lg_off[:, C:].float()).abs().max().item()
    logger.info(f"LEAK logits clean-row maxdiff={d:.4g} (noisy-row maxdiff={dn:.4g})")
    shown = 0
    for n in order:
        v = rec[n]
        if len(v) != 2:
            continue
        dd = (v[0] - v[1]).abs().max().item()
        if dd > 0 and shown < 25:
            logger.info(f"LEAK module={n} clean maxdiff={dd:.4g}")
            shown += 1
    logger.info(f"LEAK first-modules-checked={order[:6]} n={len(order)}")
    for i in range(len(cache)):
        cache[i] = (None, None, 0)


@torch.inference_mode()
def masked_generate(model, tokenizer, prompt=None, max_prompt_len=256, max_gen_len=256,
                    use_sampling=False, temp=1.0, top_k=0, top_p=0.0, remove_prompts=True,
                    window_size=1):
    assert not use_sampling, "greedy only"
    model.eval()
    mode = os.environ.get("EVALSYS_DECODE_MODE", "verified")
    bs = int(os.environ.get("EVALSYS_DRAFT_BS", "2"))
    seed = int(os.environ.get("EVALSYS_NOISE_SEED", "1234"))
    prompt_tokens = None
    if prompt is not None:
        prompt_tokens = [tokenizer.encode(t, bos=True, eos=False) for t in prompt]
        prompt_tokens = [t if len(t) < max_prompt_len else t[len(t) - max_prompt_len:]
                         for t in prompt_tokens]
    # torch.utils.checkpoint(use_reentrant=False) does NOT enter context_fn when grad
    # mode is off (torch 2.9 _checkpoint_without_reentrant_generator: "When ambient
    # grad_mode is False: yield; return").  xllm passes the per-layer lora_mask via
    # that context_fn, so under inference_mode every checkpointed layer (2 of 3 with
    # layerwise_ckpt_skip_interval=3) applies LoRA to ALL rows.  Disable layerwise
    # checkpointing for decoding so the non-checkpointed lora_runtime path is used.
    tm = model.module if hasattr(model, "module") else model
    prev_ckpt = tm.layerwise_ckpt
    tm.layerwise_ckpt = False
    _STATE["active"] = True
    try:
        if mode == "leak":
            if not _STATE.get("debug_done"):
                _leak_probe(model, tokenizer, prompt_tokens, bs)
                _STATE["debug_done"] = True
            mode = "ar"
            max_gen_len = 4
        if mode == "debug":
            if not _STATE.get("debug_done"):
                _debug(model, tokenizer, prompt_tokens, bs, seed)
                _STATE["debug_done"] = True
                _STATE["active"] = True
            mode = "ar"
            max_gen_len = 8
        if mode == "diag":
            res = {}
            for md in ("ar", "verified", "verified_nolora", "unverified"):
                res[md] = _decode(model, tokenizer, prompt_tokens, max_gen_len, md, bs, seed)
            outs, stats = res["verified"]
            if prompt_tokens is not None:
                ar = res["ar"][0]
                n_eq = 0
                for i in range(len(ar)):
                    a, v = ar[i], outs[i]
                    first = next((j for j in range(min(len(a), len(v))) if a[j] != v[j]),
                                 None if len(a) == len(v) else min(len(a), len(v)))
                    n_eq += first is None
                    stats[i]["diag_first_mismatch_vs_ar"] = -1 if first is None else first
                    stats[i]["unverified_tpf"] = res["unverified"][1][i]["tok_per_fwd"]
                    mgs = res["ar"][1][i]["_margins"]
                    vn = res["verified_nolora"][0][i]
                    f2 = next((j for j in range(min(len(a), len(vn))) if a[j] != vn[j]), None)
                    logger.info(f"DIAG row={i} ar_margin_at_mismatch="
                                f"{(mgs[first] if first is not None and first < len(mgs) else None)} "
                                f"min_margin_before={min(mgs[:first]) if first else None} "
                                f"frac_margin<0.25={sum(m < 0.25 for m in mgs) / max(len(mgs), 1):.3f} "
                                f"nolora_first_mismatch={f2} "
                                f"nolora_margin={(mgs[f2] if f2 is not None and f2 < len(mgs) else None)} "
                                f"tpf_nolora={res['verified_nolora'][1][i]['tok_per_fwd']:.3f}")
                    logger.info(f"DIAG row={i} acc_hist(m=0..bs)={stats[i]['acc_hist']} "
                                f"unv_ntok={len(res['unverified'][0][i])} unv_nfe={res['unverified'][1][i]['nfe_seq']}")
                    logger.info(f"DIAG row={i} verified==ar: {first is None} first_mismatch={first} "
                                f"len_ar={len(a)} len_ver={len(v)} tpf_ver={stats[i]['tok_per_fwd']:.3f} "
                                f"tpf_unv={stats[i]['unverified_tpf']:.3f}")
                    if i < 3:
                        for md in ("ar", "unverified"):
                            txt = tokenizer.decode(res[md][0][i][:400], cut_at_eos=True)
                            logger.info(f"DIAG row={i} [{md}] {txt[:1500]!r}")
                logger.info(f"DIAG verified==ar exact on {n_eq}/{len(ar)} rows")
        else:
            router_mode = os.environ.get("ROUTER_ANALYSIS_MODE", "")
            if router_mode:
                import router_control
                ctl = router_control.start(
                    model, prompt_tokens, max_gen_len, router_mode,
                    os.environ["ROUTER_ANALYSIS_OUT"],
                )
                try:
                    cache_mode = os.environ.get("ROUTER_CACHE_MODE", "")
                    if cache_mode == "read":
                        ar_out = ctl.load_cache()
                        ar_seconds = 0.0
                    else:
                        torch.cuda.synchronize()
                        t_ar = time.perf_counter()
                        ar_out, ar_stats = _decode(model, tokenizer, prompt_tokens, max_gen_len, "ar", bs, seed)
                        ctl.ar_margins = [s["_margins"] for s in ar_stats]
                        torch.cuda.synchronize()
                        ar_seconds = time.perf_counter() - t_ar
                        if cache_mode == "write":
                            ctl.save_cache(ar_out, ar_stats)
                    if router_mode == "record":
                        if cache_mode != "write" or mode != "ar":
                            raise ValueError("record mode requires AR decoding and route cache write")
                        outs, stats = ar_out, ar_stats
                    else:
                        ctl.set_ar_out(ar_out)
                        ctl.phase = "evaluate"
                        t_verified = time.perf_counter()
                        outs, stats = _decode(model, tokenizer, prompt_tokens, max_gen_len, mode, bs, seed)
                        torch.cuda.synchronize()
                        verified_seconds = time.perf_counter() - t_verified
                        ctl.finish(ar_out, outs, stats, ar_seconds, verified_seconds)
                finally:
                    router_control.stop()
            else:
                outs, stats = _decode(model, tokenizer, prompt_tokens, max_gen_len, mode, bs, seed)
    finally:
        _STATE["active"] = False
        tm.layerwise_ckpt = prev_ckpt
    LAST_STATS.clear()
    LAST_STATS.extend(stats)
    if prompt_tokens is None:
        return [], 0
    return [o[:max_gen_len] for o in outs], max(s["nfe_seq"] for s in stats)


def install():
    import xllm.eval.runner as _runner
    _runner.generate = masked_generate
    _orig_eval_generation = _runner.eval_generation

    def eval_generation(cfg, model, batch, task, tokenizer):
        LAST_STATS.clear()
        res = _orig_eval_generation(cfg, model, batch, task, tokenizer)
        if "prompt" in batch:
            for idx, ex in enumerate(batch["examples"]):
                if idx < len(LAST_STATS) and "metrics" in ex:
                    ex["metrics"].update({k: v for k, v in LAST_STATS[idx].items()
                                          if not k.startswith("_")})
        return res

    _runner.eval_generation = eval_generation
    logger.info(f"EVALSYS masked decoder installed: mode={os.environ.get('EVALSYS_DECODE_MODE')} "
                f"bs={os.environ.get('EVALSYS_DRAFT_BS')}")
