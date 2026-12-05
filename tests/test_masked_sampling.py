"""Lossless speculative sampling in the masked decoder (MaximizePM #34).

* ``_warp_probs`` vs a plain reference (temperature -> top-k -> top-p -> min-p).
* ``_spec_verify`` exactly: with probabilities on a 1/6 grid every acceptance
  ratio p/q has a denominator dividing 60, so a 60-point midpoint grid of
  uniforms integrates the accept/reject rule exactly; the emitted 3-token joint
  must equal the target chain p1 * p2 * p3 to fp precision.
* The whole decoder, statistically: a vectorised "soft oracle" model whose base
  and draft logits are explicit functions of what each query attends gives the
  exact warped-AR joint of the first tokens by enumeration; ``ar`` and
  ``verified`` samples must both pass chi-square tests against it.
* top_k = 1 sampling equals greedy; temperature 0 is the greedy path.
"""

import itertools
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.stats import chi2_contingency, chisquare
from torch import nn

from xllm.decoding import masked_decode
from xllm.decoding.masked import _spec_verify, _warp_probs

from tiny_transformer import EOS, VOCAB, build_tiny_mova, cpu_ops

AA = dict(temperature=0.7, top_k=20, top_p=0.8)


# --------------------------------------------------------------------------
# warping
# --------------------------------------------------------------------------
def _ref_warp(logits, temperature, top_k, top_p, min_p):
    x = np.asarray(logits, dtype=np.float64) / temperature
    V = len(x)
    if 0 < top_k < V:
        kth = np.sort(x)[::-1][top_k - 1]
        x = np.where(x < kth, -np.inf, x)
    if 0 < top_p < 1:
        e = np.exp(x - x.max())
        pr = e / e.sum()
        order = sorted(range(V), key=lambda i: -x[i])  # stable on ties, like torch.sort(stable)
        cum, keep = 0.0, np.zeros(V, bool)
        for i in order:
            if cum >= top_p:
                break
            keep[i] = True
            cum += pr[i]
        x = np.where(keep, x, -np.inf)
    e = np.exp(x - x.max())
    pr = e / e.sum()
    if min_p > 0:
        pr = np.where(pr < min_p * pr.max(), 0.0, pr)
        pr /= pr.sum()
    return pr


@pytest.mark.parametrize("temperature,top_k,top_p,min_p", [
    (1.0, 0, 1.0, 0.0), (0.7, 20, 0.8, 0.0), (0.7, 0, 0.8, 0.0), (1.3, 5, 0.0, 0.0),
    (0.5, 7, 0.95, 0.05), (1.0, 64, 0.5, 0.0), (2.0, 3, 0.99, 0.0),
])
def test_warp_matches_reference(temperature, top_k, top_p, min_p):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 3, VOCAB, generator=g) * 2
    logits[0, 0] = torch.randint(0, 4, (VOCAB,), generator=g).float()  # heavy ties
    got = _warp_probs(logits, temperature, top_k, top_p, min_p)
    assert got.dtype == torch.float32 and got.shape == logits.shape
    for idx in itertools.product(range(6), range(3)):
        ref = _ref_warp(logits[idx].numpy(), temperature, top_k, top_p, min_p)
        np.testing.assert_allclose(got[idx].numpy(), ref, atol=2e-6)
        assert ((got[idx] > 0).numpy() == (ref > 0)).all()


# --------------------------------------------------------------------------
# acceptance math, exactly
# --------------------------------------------------------------------------
def _grid_dist(g, V, unit=6, allow_zero=True):
    """Random distribution over V with probabilities in multiples of 1/unit."""
    while True:
        cuts = sorted(torch.randint(0, unit + 1, (V - 1,), generator=g).tolist())
        parts = torch.tensor([b - a for a, b in zip([0] + cuts, cuts + [unit])], dtype=torch.float64)
        if allow_zero or (parts > 0).all():
            return parts / unit


@pytest.mark.parametrize("case", range(6))
def test_spec_verify_is_exact_on_a_rational_grid(case):
    V, G = 4, 60
    g = torch.Generator().manual_seed(case)
    P1 = _grid_dist(g, V)
    P2 = torch.stack([_grid_dist(g, V) for _ in range(V)])                      # P2[x1]
    P3 = torch.stack([torch.stack([_grid_dist(g, V) for _ in range(V)]) for _ in range(V)])
    q1, q2 = _grid_dist(g, V), _grid_dist(g, V)                                 # drafts are independent
    mid = (torch.arange(G, dtype=torch.float64) + 0.5) / G
    u = torch.stack(torch.meshgrid(mid, mid, indexing="ij"), -1).reshape(-1, 2)  # G*G x 2
    R = u.shape[0]
    J = torch.zeros(V, V, V, dtype=torch.float64)
    for d1, d2 in itertools.product(range(V), range(V)):
        w = q1[d1] * q2[d2]
        if w == 0:
            continue
        p = torch.stack([P1, P2[d1], P3[d1, d2]])[None].expand(R, 3, V)
        qd = torch.stack([q1, q2])[None].expand(R, 2, V)
        d = torch.tensor([d1, d2]).expand(R, 2)
        mm, r = _spec_verify(p, qd, d, torch.full((R,), 2), u)
        w = w / R
        for k in range(3):
            sel = mm == k
            if not sel.any():
                continue
            rs = r[sel].sum(0) * w
            if k == 2:      # both accepted, bonus from P3[d1, d2]
                J[d1, d2] += rs
            elif k == 1:    # d1 accepted, x2 ~ r, then x3 ~ P3[d1, x2] (next step, lossless by induction)
                J[d1] += rs[:, None] * P3[d1]
            else:           # x1 ~ r, then AR
                J += rs[:, None, None] * P2[:, :, None] * P3
    expected = P1[:, None, None] * P2[:, :, None] * P3
    torch.testing.assert_close(J, expected, atol=1e-12, rtol=0)


def test_spec_verify_partial_block_and_full_accept():
    V = 4
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4]] * 3, dtype=torch.float64)[None]
    qd = torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2, dtype=torch.float64)[None]
    d = torch.tensor([[1, 1]])
    # nd = 1: only draft 1 is real; accepted (u*q = 0.1*1 < 0.2) -> bonus from p[:, 1]
    mm, r = _spec_verify(p, qd, d, torch.tensor([1]), torch.tensor([[0.1, 0.0]], dtype=torch.float64))
    assert mm.tolist() == [1] and torch.equal(r[0], p[0, 1])
    # rejected (0.5 * 1 >= 0.2) -> residual norm(max(0, p - q)) = (0.1, 0, 0.3, 0.4) / 0.8
    mm, r = _spec_verify(p, qd, d, torch.tensor([2]), torch.tensor([[0.5, 0.0]], dtype=torch.float64))
    assert mm.tolist() == [0]
    torch.testing.assert_close(r[0], torch.tensor([0.125, 0.0, 0.375, 0.5], dtype=torch.float64))
    # p == q at a rejection is impossible; identical distributions always accept
    mm, _ = _spec_verify(p, p[:, :2].clone(), torch.tensor([[3, 0]]), torch.tensor([2]),
                         torch.tensor([[0.999, 0.999]], dtype=torch.float64))
    assert mm.tolist() == [2]
    assert V == p.shape[-1]


# --------------------------------------------------------------------------
# whole decoder, statistically: soft oracle with known base / draft logits
# --------------------------------------------------------------------------
M = 4099


class SoftOracle(nn.Module):
    """Base logits = f(hash of the attended LoRA-off prefix); drafts = g(hash of the
    LoRA-off keys a LoRA-on query sees, its offset past them). Vectorised."""

    num_layers = 1

    def __init__(self, seed=0, ctx=1.2, draft_ctx=1.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.anchor = nn.Parameter(torch.zeros(1))
        self.R = torch.randint(1, 10**6, (4096,), generator=g).double()
        self.prior = -0.35 * torch.arange(VOCAB, dtype=torch.float64)  # shared, Zipf-ish
        self.table = torch.randn(M, VOCAB, generator=g, dtype=torch.float64) * ctx
        self.dtable = torch.randn(M, VOCAB, generator=g, dtype=torch.float64) * draft_ctx
        self.output = lambda rows, _: rows

    def base_logits_of(self, seq):
        h = int(sum(t * int(self.R[i]) for i, t in enumerate(seq))) % M
        return (self.prior + self.table[h]).numpy()

    def forward(self, tokens, multi_segments, cache, position_ids, attention_mask,
                lora_mask=None, return_hidden_states=False):
        (lc,) = cache
        bsz, slen = tokens.shape
        end = lc.count + slen
        k = lc.k if lc.k is not None else torch.zeros(bsz, lc.capacity, 1, 1, dtype=torch.long)
        v = lc.v if lc.v is not None else torch.zeros(bsz, lc.capacity, 1, 1, dtype=torch.long)
        lora = torch.zeros(bsz, slen, dtype=torch.long) if lora_mask is None else lora_mask.long()
        k[:, lc.count:end, 0, 0] = position_ids * 2 + lora
        v[:, lc.count:end, 0, 0] = tokens
        K = attention_mask.shape[-1]
        am = attention_mask[:, 0].double()                        # bsz x slen x K
        kk = k[:, :K, 0, 0]
        clean = (kk % 2 == 0).double()
        w = v[:, :K, 0, 0].double() * self.R[kk // 2] * clean
        hclean = torch.einsum("bqk,bk->bq", am, w).long()         # exact in float64
        L = torch.einsum("bqk,bk->bq", am, clean).long()
        base = self.prior + self.table[hclean % M]
        draft = self.prior + self.dtable[(hclean + 7919 * (position_ids - L + 1)) % M]
        logits = torch.where(lora[..., None].bool(), draft, base).float()
        return logits, None, [replace(lc, k=k, v=v, count=end)]


def _exact_joint(model, prompt, T, warp_kwargs):
    """{token tuple: probability} of the first T warped-AR tokens."""
    out = {}

    def rec(seq, prefix, prob):
        if len(prefix) == T:
            out[tuple(prefix)] = prob
            return
        pr = _ref_warp(model.base_logits_of(seq), min_p=0.0, **warp_kwargs)
        for t in np.nonzero(pr)[0]:
            rec(seq + [int(t)], prefix + [int(t)], prob * pr[t])

    rec(list(prompt), [], 1.0)
    return out


def _chi2_pvalue(samples, exact, proj):
    """Chi-square goodness of fit of a projection of the joint; cells with < 5 expected pooled."""
    exp = {}
    for key, p in exact.items():
        exp[proj(key)] = exp.get(proj(key), 0.0) + p
    n = len(samples)
    obs = {}
    for s in samples:
        obs[proj(tuple(s))] = obs.get(proj(tuple(s)), 0) + 1
    assert set(obs) <= set(exp), "sampled a sequence the warped AR distribution gives probability 0"
    big = [c for c in exp if exp[c] * n >= 5]
    small = [c for c in exp if exp[c] * n < 5]
    f_obs = [obs.get(c, 0) for c in big] + ([sum(obs.get(c, 0) for c in small)] if small else [])
    f_exp = [exp[c] * n for c in big] + ([sum(exp[c] for c in small) * n] if small else [])
    f_exp = np.array(f_exp) * (n / sum(f_exp))
    tv = 0.5 * sum(abs(obs.get(c, 0) / n - exp[c]) for c in exp)
    return chisquare(f_obs, f_exp).pvalue, tv


SOFT_PROMPT = [1, 9, 4, 33, 17]
T_TOK = 6
N_SAMPLES = 20000


def _soft_samples(mode, block_size, seed, n=N_SAMPLES, **kw):
    res = masked_decode(SoftOracle(), [SOFT_PROMPT] * n, T_TOK, eos_id=EOS, vocab_size=VOCAB,
                        mode=mode, block_size=block_size, ignore_eos=True, kv_margin=8,
                        seed=seed, **{**AA, **kw})
    assert all(len(o) == T_TOK for o in res.tokens)
    return res


@pytest.fixture(scope="module")
def soft_exact():
    return _exact_joint(SoftOracle(), SOFT_PROMPT, T_TOK, AA)


@pytest.mark.parametrize("mode,block_size", [("ar", 1), ("verified", 1), ("verified", 2),
                                             ("verified", 4)])
def test_decoder_samples_the_warped_ar_distribution(soft_exact, mode, block_size):
    res = _soft_samples(mode, block_size, seed=11 + block_size)
    projections = {f"x{t + 1}": (lambda key, t=t: key[t]) for t in range(T_TOK)}
    projections.update({f"x{t + 1}x{t + 2}": (lambda key, t=t: key[t:t + 2]) for t in range(T_TOK - 1)})
    projections["x1x2x3"] = lambda key: key[:3]
    for name, proj in projections.items():
        pv, tv = _chi2_pvalue(res.tokens, soft_exact, proj)
        assert pv > 1e-3, (mode, block_size, name, pv, tv)
    if mode == "verified":
        acc = [st["mean_accepted"] for st in res.stats]
        # partial acceptance: the test exercises both the accept and the residual branch
        assert 0.1 < sum(acc) / len(acc) < block_size * 0.9 or block_size == 1


def test_verified_and_ar_samples_are_indistinguishable():
    """Two-sample test (no reference needed): ar vs verified-4 on the first 3 tokens."""
    a = _soft_samples("ar", 1, seed=101).tokens
    b = _soft_samples("verified", 4, seed=202).tokens
    keys = sorted({tuple(x[:3]) for x in a + b})
    ca = [sum(1 for x in a if tuple(x[:3]) == k) for k in keys]
    cb = [sum(1 for x in b if tuple(x[:3]) == k) for k in keys]
    keep = [i for i in range(len(keys)) if ca[i] + cb[i] >= 10]
    rest = [i for i in range(len(keys)) if ca[i] + cb[i] < 10]
    table = [[ca[i] for i in keep], [cb[i] for i in keep]]
    if sum(ca[i] + cb[i] for i in rest):
        table[0].append(sum(ca[i] for i in rest))
        table[1].append(sum(cb[i] for i in rest))
    assert chi2_contingency(table).pvalue > 1e-3


# --------------------------------------------------------------------------
# limits, determinism, greedy path
# --------------------------------------------------------------------------
PROMPTS = [[1, 5, 9, 13, 17, 21, 25], [1, 7, 3], [1, 40, 41, 42, 43], [1, 11]]


@pytest.fixture(scope="module")
def tiny():
    return build_tiny_mova(seed=0)


@pytest.mark.parametrize("mode,block_size", [("ar", 1), ("verified", 2), ("verified", 4)])
def test_top_k_one_equals_greedy(tiny, mode, block_size):
    with cpu_ops():
        greedy = masked_decode(tiny, PROMPTS, 14, eos_id=EOS, vocab_size=VOCAB, mode=mode,
                               block_size=block_size)
        topk1 = masked_decode(tiny, PROMPTS, 14, eos_id=EOS, vocab_size=VOCAB, mode=mode,
                              block_size=block_size, temperature=0.7, top_k=1, top_p=0.8, seed=5)
        explicit0 = masked_decode(tiny, PROMPTS, 14, eos_id=EOS, vocab_size=VOCAB, mode=mode,
                                  block_size=block_size, temperature=0.0, top_k=20, top_p=0.8, seed=5)
    assert topk1.tokens == greedy.tokens
    assert explicit0.tokens == greedy.tokens and explicit0.stats == greedy.stats
    if mode == "verified":
        # drafts are the LoRA argmax too, so acceptance is the greedy acceptance
        assert topk1.stats == greedy.stats


def test_sampling_is_seeded_and_stats_are_sane(tiny):
    kw = dict(eos_id=EOS, vocab_size=VOCAB, mode="verified", block_size=4, ignore_eos=True,
              temperature=1.0, check_ranks=True)  # check_ranks is a no-op without torch.distributed
    with cpu_ops():
        a = masked_decode(tiny, PROMPTS, 20, seed=3, **kw)
        b = masked_decode(tiny, PROMPTS, 20, seed=3, **kw)
        c = masked_decode(tiny, PROMPTS, 20, seed=4, **kw)
    assert a.tokens == b.tokens and a.stats == b.stats
    assert a.tokens != c.tokens
    for out, st in zip(a.tokens, a.stats):
        assert len(out) == 20
        assert st["tokens_per_forward"] == pytest.approx(len(out) / st["nfes"])
        assert 0.0 <= st["mean_accepted"] <= 4


def test_rejects_negative_temperature(tiny):
    with pytest.raises(ValueError):
        masked_decode(tiny, PROMPTS, 4, eos_id=EOS, vocab_size=VOCAB, temperature=-1.0)
