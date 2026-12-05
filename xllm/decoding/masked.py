"""LoRA-draft-masked block-diffusion decoder (lossless self-speculative decoding).

Block-diffusion LoRA checkpoints trained with a per-token ``lora_mask`` apply
LoRA only to the noisy draft block (prompt = 0, noisy = 1, clean = 0), and the
draft is trained to match the frozen base's logits. Two consequences for
decoding:

  * the prompt and every committed token must be encoded with LoRA *off*, i.e.
    their KV is exactly the base model's KV;
  * drafts come from noisy slots run with LoRA *on*, attending the base KV.

Training layout of a draft block (block size ``bs``, full-noise
``[noisy | clean]`` packing): a noisy token at offset q of block b sees the
clean tokens of blocks < b and the noisy tokens of block b at offsets <= q;
noisy tokens are fresh uniform ids in ``[0, vocab_size)``; noisy position p
shares its position id with clean p and is trained to predict the token at
p + 1. So a block whose clean context is ``[0, s)`` drafts tokens s+1 .. s+bs,
token s being the base's own next token from position s - 1.

One decode step is a single forward over a window of ``W = C + G * bs`` slots
with a per-token ``lora_mask`` and an explicit attention mask:

  * ``C = bs + 1`` clean slots (LoRA off): slot 0 holds g, the base's token for
    position c (c = number of committed tokens in the cache), slots 1..bs hold
    the drafts d_1..d_bs for positions c+1 .. c+bs. Clean slot j attends the
    valid cache and clean slots <= j, so its logits are base logits.
  * ``G = bs + 1`` noisy groups (LoRA on): group m drafts positions
    c+m+1 .. c+m+bs and attends the valid cache, clean slots <= m and its own
    block causally -- the training draft block whose clean context ends at c+m.

Modes:
  verified: the base checks d_j against its argmax at clean slot j-1; the
            longest matching prefix m is accepted, g' = base argmax at slot m
            is the bonus token, and group m supplies the next drafts (one group
            per possible m, so every step emits 1 + m tokens and has a fresh
            draft). The output is exactly base greedy decoding.
  ar:       base greedy, one token per forward with LoRA disabled (reference).

Sampling (``temperature > 0``): lossless speculative sampling (Leviathan et al.
2023, Chen et al. 2023). Both distributions are warped identically, in the
vLLM / SGLang order temperature -> top-k -> top-p -> min-p: the target p_j is
the base's distribution at clean slot j-1 and the draft q_j is the LoRA's at
offset j-1 of the noisy group that produced the drafts; d_j is *sampled* from
q_j. Verification is sequential: d_j is accepted with probability
min(1, p_j(d_j) / q_j(d_j)); at the first rejection the bonus is sampled from
norm(max(0, p_j - q_j)) and the step stops; if every draft is accepted the
bonus is sampled from p at the last clean slot. Alignment: group m's offset k
logits predict the token at c'+1+k where c' = c+m+1 is the next step's commit
point, conditioned on the committed prefix [0, c') minus its last token (g')
plus the fixed noise ids -- never on g' or on the other drafts. q_j therefore
does not depend on g' or d_{<j}, and given everything p_j conditions on, d_j is
an independent draw from exactly the q_j used in the test, which is all the
speculative-sampling proof needs: every emitted token is distributed exactly as
warped autoregressive sampling from the base. ``ar`` mode samples p directly.
Random choices come from a dedicated generator seeded with ``seed`` (separate
from the noise generator, so noise ids are unchanged); logits are gathered to
every TP rank, so ranks issuing identical calls make identical choices
(``check_ranks`` verifies this). ``temperature == 0`` keeps the greedy path
bit-identical, ignoring top-k/top-p/min-p.

KV hygiene: only clean slots of accepted tokens become valid cache entries
(tracked by a per-row bitmap); noisy-slot and rejected-draft KV is never
attended. Clean tokens never attend noisy slots and carry lora_mask = 0, so the
committed cache is exactly base KV.

KV slot reuse: a step writes all W window slots, but only its clean slots can
ever become valid. The next window therefore starts C slots later (not W), so
it overwrites the previous step's noisy slots, which were never valid. Rejected
clean slots stay invalid in the bitmap and are reclaimed by compaction when the
buffer fills.

Data parallelism: every forward all-gathers FSDP shards across ranks, so all
ranks must run the same number of forwards. Each step all-reduces the number of
active rows; a rank with nothing left (or a padding batch, ``prompt_tokens is
None``) keeps issuing dummy forwards of the same LoRA state until every rank is
done. Prefill is always LoRA-off and steps are LoRA-on iff the mode drafts, on
every rank, so collectives stay matched without any harness changes.
"""

import os
import time
import zlib
from dataclasses import dataclass, field, replace
from logging import getLogger
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from xllm.lora import disable_lora
from xllm.modules.model_parallel import gather_from_model_parallel_region
from xllm.modules.multihead_attention import (
    MASKED_CACHE_ATTN_IMPLS,
    MASKED_CACHE_KV_ALIGN,
    PreallocatedKVCache,
)

logger = getLogger()

DECODE_MODES = ("verified", "ar")
MASKED_DECODER_METRICS = ("tokens_per_forward", "mean_accepted")


def _round_up(x: int, multiple: int = MASKED_CACHE_KV_ALIGN) -> int:
    return (x + multiple - 1) // multiple * multiple


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def _world_max(x: int, device: torch.device) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return x
    t = torch.tensor([x], device=device, dtype=torch.long)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


def _new_cache(model, capacity: int, attn_impl: str) -> List[PreallocatedKVCache]:
    return [PreallocatedKVCache(capacity=capacity, impl=attn_impl) for _ in range(model.num_layers)]


def _fwd(model, tokens, pos, mask, cache, lora_mask, hidden_rows=None):
    """One forward. ``lora_mask`` bool [B, W], or None to run the base model."""
    if lora_mask is None:
        with disable_lora(model):
            return _fwd_inner(model, tokens, pos, mask, cache, None, hidden_rows)
    return _fwd_inner(model, tokens, pos, mask, cache, lora_mask, hidden_rows)


def _fwd_inner(model, tokens, pos, mask, cache, lora_mask, hidden_rows):
    kwargs = dict(cache=cache, position_ids=pos, attention_mask=mask, lora_mask=lora_mask)
    if hidden_rows is None:
        logits, _, new_cache = model(tokens, False, **kwargs)
    else:
        # Prefill: project only each row's last prompt position to the vocab.
        h, _, new_cache = model(tokens, False, return_hidden_states=True, **kwargs)
        rows = h[torch.arange(h.shape[0], device=h.device), hidden_rows]
        logits = getattr(model, "module", model).output(rows.unsqueeze(1), None)
    # FSDP may re-create the input list when casting inputs; adopt the returned one.
    cache[:] = new_cache
    return gather_from_model_parallel_region(logits.contiguous())


def _warp_probs(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
                min_p: float) -> torch.Tensor:
    """fp32 sampling distribution over the last dim: temperature -> top-k -> top-p -> min-p.

    Same order as vLLM / SGLang. top-k keeps every token tied with the k-th
    value; top-p keeps the smallest descending-probability prefix whose mass
    reaches ``top_p`` (always at least one token; ties in token-id order); min-p keeps tokens whose
    probability is >= ``min_p`` times the largest. ``top_k <= 0``,
    ``top_p <= 0 or >= 1`` and ``min_p <= 0`` disable the respective filter.
    """
    x = logits.float() / temperature
    V = x.shape[-1]
    neg = float("-inf")
    use_k, use_p = 0 < top_k < V, 0 < top_p < 1
    if use_k:
        vals, idx = torch.topk(x, top_k, dim=-1)               # sorted descending
        x = x.masked_fill(x < vals[..., -1:], neg)
    if use_p:
        # Top-p over the sorted top-k values, unless ties at the k-th value
        # kept more than k tokens: then sort everything.
        # Ties are ordered by token id (stable sorts), so the cut is deterministic.
        if not use_k or bool(((x > neg).sum(-1) > top_k).any()):
            vals, idx = torch.sort(x, dim=-1, descending=True, stable=True)
        else:
            idx, perm = idx.sort(dim=-1)
            vals, perm2 = vals.gather(-1, perm).sort(dim=-1, descending=True, stable=True)
            idx = idx.gather(-1, perm2)
        ps = torch.softmax(vals, dim=-1)
        drop = (ps.cumsum(-1) - ps) >= top_p                    # mass before this token already >= top_p
        drop[..., 0] = False
        x = torch.full_like(x, neg).scatter(-1, idx, vals.masked_fill(drop, neg))
    probs = torch.softmax(x, dim=-1)
    if min_p > 0:
        probs = probs.masked_fill(probs < min_p * probs.amax(-1, keepdim=True), 0.0)
        probs = probs / probs.sum(-1, keepdim=True)
    return probs


def _sample(probs: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """One draw per row of ``probs`` (last dim), as argmax_i p_i / E_i with E_i ~ Exp(1)."""
    e = torch.empty_like(probs).exponential_(generator=gen).clamp_min_(torch.finfo(probs.dtype).tiny)
    return (probs / e).argmax(-1)


def _spec_verify(p: torch.Tensor, qd: torch.Tensor, d: torch.Tensor, nd: torch.Tensor,
                 u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Speculative-sampling verification of one block per row.

    ``p`` [B, bs+1, V]: target distributions (p[:, j] is the target for draft
    j+1, p[:, bs] the bonus after a full accept); ``qd`` [B, bs, V]: the draft
    distributions d was sampled from; ``d`` [B, bs] drafts; ``nd`` [B] number of
    real drafts; ``u`` [B, bs] uniforms in [0, 1). Draft j+1 is accepted iff
    u_j * q_j(d_j) < p_j(d_j), i.e. with probability min(1, p/q). Returns
    (mm, r): mm [B] accepted drafts (longest accepted prefix), r [B, V] the
    distribution of the token after them: norm(max(0, p - q)) at the first
    rejection, p[:, mm] when every real draft was accepted.
    """
    bs = d.shape[1]
    has = torch.arange(bs, device=d.device)[None] < nd[:, None]
    p_d = p[:, :bs].gather(2, d[..., None])[..., 0]
    q_d = qd.gather(2, d[..., None])[..., 0]
    accept = (u * q_d < p_d) & has
    mm = accept.int().cumprod(1).sum(1)
    rb = torch.arange(d.shape[0], device=d.device)
    p_m = p[rb, mm]
    resid = (p_m - qd[rb, mm.clamp(max=bs - 1)]).clamp_min_(0.0)
    rs = resid.sum(-1, keepdim=True)
    # rs > 0 whenever a draft is rejected (p(d) < q(d) moves mass elsewhere); guard fp anyway.
    resid = torch.where(rs > 0, resid / rs.clamp_min(1e-30), p_m)
    return mm, torch.where((mm < nd)[:, None], resid, p_m)


def _forced_accept(tpf: float, step: int, emitted: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Accepted drafts per row so that after ``step`` steps each row has emitted
    floor(step * tpf) tokens (one bonus + mm drafts per step), within [0, n - 1]."""
    want = int(step * tpf) - emitted - 1
    return torch.minimum(want.clamp(min=0), n - 1)


def _check_ranks_agree(outs: List[List[int]], nfe: List[int], dev: torch.device) -> None:
    """Raise if the model-parallel ranks generated different tokens (one collective pair)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    from xllm.distributed.initialize import get_model_parallel_group, model_parallel_is_initialized
    group = get_model_parallel_group() if model_parallel_is_initialized() else None
    h = zlib.crc32(repr((outs, nfe)).encode())
    lo = torch.tensor([h], device=dev, dtype=torch.long)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
    if int(lo.item()) != int(hi.item()):
        raise RuntimeError(f"masked decode: ranks disagree (token hash {h} vs min {int(lo.item())} "
                           f"max {int(hi.item())})")
    logger.info(f"masked decode: rank check ok (token hash {h})")


def _select_rows(cache, keep: torch.Tensor) -> None:
    # Layer by layer and in place: building a new list of fresh per-layer
    # buffers would keep every old layer alive until the list is complete,
    # i.e. briefly hold two copies of the whole cache.
    for i, layer_cache in enumerate(cache):
        cache[i] = layer_cache.select_rows(keep)


def _compact(cache, valid: torch.Tensor, count: int) -> Tuple[torch.Tensor, int]:
    """Move each row's valid slots to the front. Returns (new_valid, new_count)."""
    nvalid = valid[:, :count].sum(1)
    newc = int(nvalid.max().item())
    # Attention is order-invariant over keys (positions live in the rotated K),
    # but keep the stable order anyway for readability of the buffer.
    order = torch.sort((~valid[:, :count]).to(torch.int8), dim=1, stable=True).indices
    cache[:] = [layer_cache.gather_slots(order, newc) for layer_cache in cache]
    new_valid = torch.zeros_like(valid)
    new_valid[:, :newc] = torch.arange(newc, device=valid.device)[None] < nvalid[:, None]
    return new_valid, newc


@dataclass
class MaskedDecodeResult:
    tokens: List[List[int]]
    nfes: int
    stats: List[Dict[str, float]]
    # Wall-clock timing (seconds since the call started, host-synchronised):
    # prefill_time is when every row's first token is known (time to first
    # token for the batch), finish_times[i] is when row i emitted its last token.
    prefill_time: float = 0.0
    finish_times: List[float] = field(default_factory=list)
    total_time: float = 0.0
    steps: int = 0  # decode steps (forwards after prefill) this rank ran with live rows


@torch.inference_mode()
def masked_decode(
    model,
    prompt_tokens: Optional[Sequence[Sequence[int]]],
    max_gen_len: int,
    *,
    eos_id: int,
    vocab_size: int,
    block_size: int = 2,
    mode: str = "verified",
    stop_ids: Sequence[int] = (),
    noise_seed: int = 1234,
    attn_impl: str = "sdpa",
    kv_slot_reuse: bool = True,
    kv_margin: Optional[int] = None,
    ignore_eos: bool = False,
    on_tokens: Optional[Callable[[int, List[int]], None]] = None,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: Optional[int] = None,
    check_ranks: Optional[bool] = None,
    forced_tpf: Optional[float] = None,
) -> MaskedDecodeResult:
    """Decode ``prompt_tokens`` (None = padding batch, run dummy forwards).

    ``temperature == 0`` (default) is greedy decoding. ``temperature > 0``
    samples from the base distribution warped by temperature -> ``top_k`` ->
    ``top_p`` -> ``min_p`` (lossless speculative sampling in verified mode, see
    the module docstring), drawing from a generator seeded with ``seed`` (None =
    0). ``check_ranks`` (default: env ``MASKED_DECODE_CHECK_RANKS=1``) checks at
    the end that every model-parallel rank produced the same tokens.

    Generation of a row stops after ``eos_id`` or any of ``stop_ids`` (the stop
    token is kept) or after ``max_gen_len`` tokens. ``kv_margin`` is the number of
    spare cache slots (beyond prompt + generation + two windows) before rejected
    slots are compacted away; None picks a default. ``ignore_eos`` disables
    ``eos_id`` and ``stop_ids`` so every row emits exactly ``max_gen_len`` tokens
    (fixed output length, for speed benchmarks). ``on_tokens(row, new_tokens)``, if
    given, is called at the existing host syncs with the tokens each row gained
    (after prefill and after every step) -- for streaming servers; it does not
    change the generated tokens.

    ``forced_tpf`` (verified mode, speed benchmarks only) overrides the number of
    accepted drafts so every row emits ``forced_tpf`` tokens per decode step on
    average (per row, the first k steps emit floor(k * forced_tpf) tokens in
    total, capped at bs + 1 per step). Each step still runs the full forward and
    verification, so step cost is unchanged, but the tokens are NOT the model's
    output. This is the "1K/8K throughput test" of arXiv 2609.04010 (Sec. 5):
    TPF is measured on real prompts, then imposed on random-prompt decoding.
    """
    if mode not in DECODE_MODES:
        raise ValueError(f"decode_mode must be one of {DECODE_MODES}, got {mode!r}")
    if attn_impl not in MASKED_CACHE_ATTN_IMPLS:
        raise ValueError(f"attn impl must be one of {MASKED_CACHE_ATTN_IMPLS}, got {attn_impl!r}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if max_gen_len < 1:
        raise ValueError(f"max_gen_len must be >= 1, got {max_gen_len}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if forced_tpf is not None:
        if mode != "verified":
            raise ValueError("forced_tpf needs decode_mode=verified")
        if not 1.0 <= forced_tpf <= block_size + 1:
            raise ValueError(f"forced_tpf must be in [1, block_size + 1], got {forced_tpf}")
    if check_ranks is None:
        check_ranks = os.environ.get("MASKED_DECODE_CHECK_RANKS", "0") == "1"
    sampling = temperature > 0
    model.eval()
    dev = _model_device(model)
    bs = block_size
    B = 0 if prompt_tokens is None else len(prompt_tokens)
    stops = set() if ignore_eos else {int(eos_id), *(int(t) for t in stop_ids)}

    C, G = (1, 0) if mode == "ar" else (bs + 1, bs + 1)
    W = C + G * bs
    stride = C if kv_slot_reuse else W  # cache slots consumed per step

    # ---- static window layout -------------------------------------------
    slot = torch.arange(W, device=dev)
    slot_is_clean = slot < C
    slot_j = slot.clamp(max=C - 1)                 # clean index
    slot_g = (slot - C).clamp(min=0) // bs         # noisy group == branch m
    slot_k = (slot - C).clamp(min=0) % bs          # offset inside the block
    q_clean, k_clean = slot_is_clean[:, None], slot_is_clean[None, :]
    window_mask = (
        (q_clean & k_clean & (slot_j[None, :] <= slot_j[:, None]))           # clean -> clean, causal
        | (~q_clean & ~k_clean & (slot_g[:, None] == slot_g[None, :])
           & (slot_k[None, :] <= slot_k[:, None]))                           # noisy -> own block, causal
        | (~q_clean & k_clean & (slot_j[None, :] <= slot_g[:, None]))        # noisy m -> clean <= m
    )
    eye = torch.eye(W, dtype=torch.bool, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(noise_seed)
    if sampling:
        sgen = torch.Generator(device=dev)  # sampling choices; separate so noise ids are unchanged
        sgen.manual_seed(0 if seed is None else int(seed))

        def warp(lg):
            return _warp_probs(lg, temperature, top_k, top_p, min_p)
    qd = None  # sampling + verified: [Ba, bs, V] warped draft distributions of win[:, 1:]

    outs: List[List[int]] = [[] for _ in range(B)]
    nfe = [1] * B
    acc_sum = [0] * B
    acc_n = [0] * B
    done = [False] * B
    t0 = time.time()
    tp0 = time.perf_counter()
    prefill_time = 0.0
    finish_times = [0.0] * B
    steps = 0

    # ---------------- prefill (LoRA off) ----------------
    if B:
        P = torch.tensor([len(t) for t in prompt_tokens], device=dev)
        Pmax = int(max(len(t) for t in prompt_tokens))
        # Room for every committed token plus a margin of steps before compaction.
        # The margin is counted in slots consumed per step (C with slot reuse,
        # W without), so reuse does not pay for headroom it never uses.
        margin = min(64 * stride, 2048) if kv_margin is None else kv_margin
        kmax = _round_up(Pmax + max_gen_len + margin + 2 * W)
        cache = _new_cache(model, kmax, attn_impl)
        toks = torch.zeros(B, Pmax, dtype=torch.long, device=dev)
        for i, t in enumerate(prompt_tokens):
            toks[i, :len(t)] = torch.tensor(list(t), dtype=torch.long, device=dev)
        real = torch.arange(Pmax, device=dev)[None] < P[:, None]
        m = torch.ones(Pmax, Pmax, dtype=torch.bool, device=dev).tril()[None]
        m = (m & real[:, None, :] & real[:, :, None]) | torch.eye(Pmax, dtype=torch.bool, device=dev)[None]
        mask = torch.zeros(B, 1, Pmax, _round_up(Pmax), dtype=torch.bool, device=dev)
        mask[:, 0, :, :Pmax] = m
        pos = torch.arange(Pmax, device=dev)[None].expand(B, Pmax).contiguous()
        lg0 = _fwd(model, toks, pos, mask, cache, None, hidden_rows=P - 1)[:, 0]
        g0 = _sample(warp(lg0), sgen) if sampling else lg0.argmax(-1)
        del lg0

        valid = torch.zeros(B, kmax, dtype=torch.bool, device=dev)
        valid[:, :Pmax] = real
        count = Pmax
        c = P.clone()                                    # committed tokens in cache
        win = torch.zeros(B, C, dtype=torch.long, device=dev)
        win[:, 0] = g0
        n = torch.ones(B, dtype=torch.long, device=dev)  # real clean slots in window
        fe = torch.zeros(B, dtype=torch.long, device=dev)  # forced_tpf: tokens emitted by steps
        for i, g in enumerate(g0.tolist()):  # host sync: first tokens are known
            outs[i].append(g)
            done[i] = g in stops or max_gen_len <= 1
        prefill_time = time.perf_counter() - tp0
        for i in range(B):
            finish_times[i] = prefill_time
            if on_tokens is not None:
                on_tokens(i, list(outs[i]))
        rows = [i for i in range(B) if not done[i]]
        if len(rows) < B and rows:
            keep = torch.tensor(rows, device=dev, dtype=torch.long)
            _select_rows(cache, keep)
            valid, c, win, n, fe = valid[keep], c[keep], win[keep], n[keep], fe[keep]
    else:
        cache = _new_cache(model, MASKED_CACHE_KV_ALIGN, attn_impl)
        tk = torch.zeros(1, 1, dtype=torch.long, device=dev)
        mask = torch.zeros(1, 1, 1, MASKED_CACHE_KV_ALIGN, dtype=torch.bool, device=dev)
        mask[..., 0] = True
        _fwd(model, tk, tk, mask, cache, None, hidden_rows=torch.zeros(1, dtype=torch.long, device=dev))
        rows = []

    # ---------------- decode steps ----------------
    while _world_max(len(rows), dev) > 0:
        if not rows:
            # Idle rank: same LoRA state as a real step keeps collectives matched.
            dummy = _new_cache(model, _round_up(W), attn_impl)
            tk = torch.zeros(1, W, dtype=torch.long, device=dev)
            mk = torch.zeros(1, 1, W, _round_up(W), dtype=torch.bool, device=dev)
            mk[0, 0, :, :W] = torch.ones(W, W, dtype=torch.bool, device=dev).tril()
            _fwd(model, tk, slot[None], mk, dummy, (~slot_is_clean)[None] if G else None)
            continue
        steps += 1
        Ba = len(rows)
        if _round_up(count + W) > kmax:
            valid, count = _compact(cache, valid, count)
            if _round_up(count + W) > kmax:
                raise RuntimeError(f"KV buffer overflow: count={count} W={W} capacity={kmax}")
        kv_len = _round_up(count + W)
        # The layers advanced their write offset by W; with slot reuse the window
        # starts at the decoder's offset instead (over the last never-valid slots).
        cache[:] = [replace(layer_cache, count=count) for layer_cache in cache]

        clean_real = slot_is_clean[None] & (slot_j[None] < n[:, None])
        noisy_real = (~slot_is_clean)[None] & (slot_g[None] < n[:, None])
        real = clean_real | noisy_real
        pos = torch.where(slot_is_clean[None], c[:, None] + slot_j[None],
                          c[:, None] + slot_g[None] + 1 + slot_k[None])
        pos = torch.where(real, pos, c[:, None])
        noise = torch.randint(0, vocab_size, (Ba, W), device=dev, generator=gen)
        tok = torch.where(slot_is_clean[None], win.gather(1, slot_j[None].expand(Ba, W)), noise)
        tok = torch.where(real, tok, torch.zeros_like(tok))

        mask = torch.zeros(Ba, W, kv_len, dtype=torch.bool, device=dev)
        mask[:, :, :count] = valid[:, None, :count] & real[:, :, None]
        # Unreal slots attend only themselves: no query row is ever fully masked.
        mask[:, :, count:count + W] = (window_mask[None] & real[:, :, None] & real[:, None, :]) | eye
        logits = _fwd(model, tok, pos, mask[:, None], cache, noisy_real if G else None)
        if not sampling:
            A = logits.argmax(-1)                                         # Ba x W

        # ---- accept ----
        if sampling:
            # Speculative sampling; see the module docstring. All random calls
            # below have the same shapes and order on every TP rank.
            p = warp(logits[:, :C])                                       # Ba x C x V
            if mode == "verified" and qd is not None:
                u = torch.rand(Ba, bs, device=dev, generator=sgen)
                mm, p_m = _spec_verify(p, qd, win[:, 1:], n - 1, u)
            else:  # ar, or the first verified step (no drafts yet)
                mm = torch.zeros(Ba, dtype=torch.long, device=dev)
                p_m = p[:, 0]
            if forced_tpf is not None:
                mm = _forced_accept(forced_tpf, steps, fe, n)
                p_m = p[torch.arange(Ba, device=dev), mm]
            gnew = _sample(p_m, sgen)
            del p, p_m
        elif mode == "verified":
            match = (A[:, :C - 1] == win[:, 1:]) & (torch.arange(1, C, device=dev)[None] < n[:, None])
            mm = match.int().cumprod(1).sum(1)
        else:
            mm = torch.zeros(Ba, dtype=torch.long, device=dev)
        if forced_tpf is not None and not sampling:
            mm = _forced_accept(forced_tpf, steps, fe, n)
        if forced_tpf is not None:
            fe = fe + mm + 1
        if not sampling:
            gnew = A.gather(1, mm[:, None])[:, 0]
        valid[:, count:count + C] = torch.arange(C, device=dev)[None] <= mm[:, None]
        count += stride
        c = c + mm + 1
        old_drafts = win[:, 1:]
        win = torch.zeros_like(win)
        win[:, 0] = gnew
        if G:
            didx = C + mm[:, None] * bs + torch.arange(bs, device=dev)[None]
            if sampling:
                qd = warp(logits[torch.arange(Ba, device=dev)[:, None], didx])  # Ba x bs x V
                win[:, 1:] = _sample(qd, sgen)
            else:
                win[:, 1:] = A.gather(1, didx)
            n = torch.full_like(n, C)
        del logits

        # ---- bookkeeping (one host sync) ----
        host = torch.cat([mm[:, None], gnew[:, None], old_drafts], 1).tolist()
        t_step = time.perf_counter() - tp0
        newly_done = []
        for r, i in enumerate(rows):
            nfe[i] += 1
            m_r, g_r = host[r][0], host[r][1]
            if mode == "verified":
                acc_sum[i] += m_r
                acc_n[i] += 1
            o = outs[i]
            n0 = len(o)
            for t in host[r][2:2 + m_r] + [g_r]:
                o.append(t)
                if t in stops or len(o) >= max_gen_len:
                    done[i] = True
                    break
            finish_times[i] = t_step
            if on_tokens is not None:
                on_tokens(i, o[n0:])
            if done[i]:
                newly_done.append(r)
        if newly_done:
            drop = set(newly_done)
            keep_r = [r for r in range(Ba) if r not in drop]
            rows = [rows[r] for r in keep_r]
            if rows:
                kt = torch.tensor(keep_r, device=dev, dtype=torch.long)
                _select_rows(cache, kt)
                valid, c, win, n, fe = valid[kt], c[kt], win[kt], n[kt], fe[kt]
                if qd is not None:
                    qd = qd[kt]
            else:
                cache = []
                qd = None
    del cache, qd
    if check_ranks:
        _check_ranks_agree(outs, nfe, dev)

    stats = [
        {
            "tokens_per_forward": len(outs[i]) / nfe[i],
            "mean_accepted": acc_sum[i] / acc_n[i] if acc_n[i] else 0.0,
            "nfes": nfe[i],
        }
        for i in range(B)
    ]
    if B:
        logger.info(
            f"masked decode: mode={mode} block_size={bs} B={B} steps={steps} "
            f"sampling={'off' if not sampling else f'T={temperature},top_k={top_k},top_p={top_p},min_p={min_p},seed={seed}'} "
            f"time={time.time() - t0:.1f}s mean_tokens_per_forward="
            f"{sum(s['tokens_per_forward'] for s in stats) / B:.3f}"
        )
    return MaskedDecodeResult(outs, max(nfe, default=0), stats, prefill_time=prefill_time,
                              finish_times=finish_times, total_time=time.perf_counter() - tp0,
                              steps=steps)


def resolve_token_id(tokenizer, token: str) -> int:
    """Map a token string (or a decimal id) to a single vocabulary id."""
    if token.isdigit():
        return int(token)
    hf = getattr(tokenizer, "_tokenizer", None)
    if hf is not None and hasattr(hf, "convert_tokens_to_ids"):
        tid = hf.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(hf, "unk_token_id", None):
            return tid
    ids = tokenizer.encode(token, bos=False, eos=False)
    if len(ids) == 1:
        return int(ids[0])
    raise ValueError(f"stop token {token!r} is not a single token (encodes to {ids})")


def masked_generate(cfg, model, tokenizer, prompts: Optional[List[str]], max_prompt_len: int,
                    max_gen_len: int):
    """Decoder-registry entry point; ``cfg`` is a ValidConf."""
    prompt_tokens = None
    if prompts is not None:
        prompt_tokens = [tokenizer.encode(t, bos=True, eos=False) for t in prompts]
        prompt_tokens = [t if len(t) < max_prompt_len else t[len(t) - max_prompt_len:]
                         for t in prompt_tokens]
    stop_ids = (resolve_token_id(tokenizer, cfg.stop_token),) if cfg.stop_token else ()
    result = masked_decode(
        model, prompt_tokens, max_gen_len,
        eos_id=tokenizer.eos_id, vocab_size=tokenizer.vocab_size,
        block_size=cfg.draft_block_size, mode=cfg.decode_mode, stop_ids=stop_ids,
        noise_seed=cfg.noise_seed, attn_impl=cfg.decode_attn_impl,
        kv_slot_reuse=cfg.kv_slot_reuse, ignore_eos=cfg.ignore_eos,
        **(dict(temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p, seed=cfg.noise_seed)
           if cfg.use_sampling and cfg.temperature > 0 else {}),
    )
    return result.tokens, result.nfes, result.stats
