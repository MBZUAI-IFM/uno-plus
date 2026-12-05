from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from xllm.config import ValidConf
from xllm.decoding import masked_decode, masked_generate
from xllm.eval.runner import DECODERS

from tiny_transformer import EOS, VOCAB, build_tiny_mova, cpu_ops, greedy_reference

PROMPTS = [[1, 5, 9, 13, 17, 21, 25], [1, 7, 3], [1, 40, 41, 42, 43], [1, 11]]


def _decode(model, prompts=PROMPTS, max_gen_len=14, **kwargs):
    kwargs.setdefault("eos_id", EOS)
    kwargs.setdefault("vocab_size", VOCAB)
    with cpu_ops():
        return masked_decode(model, prompts, max_gen_len, **kwargs)


# --------------------------------------------------------------------------
# Real tiny MoVA + LoRA model
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model():
    return build_tiny_mova(seed=0)


def test_ar_matches_uncached_greedy(model):
    res = _decode(model, mode="ar")
    with cpu_ops():
        for prompt, out in zip(PROMPTS, res.tokens):
            assert out == greedy_reference(model, prompt, 14)


@pytest.mark.parametrize("block_size", [2, 4, 8])
def test_verified_matches_ar(model, block_size):
    ar = _decode(model, mode="ar")
    ver = _decode(model, mode="verified", block_size=block_size)
    assert ver.tokens == ar.tokens


@pytest.fixture(scope="module")
def shared_expert_model():
    return build_tiny_mova(
        seed=0, lora_expert_mode="shared", lora_targets="wq,wk,wv,wo,fc1,fc2,fc3,experts",
    )


@pytest.mark.parametrize("block_size", [2, 4])
def test_verified_matches_ar_with_shared_expert_lora(shared_expert_model, block_size):
    ar = _decode(shared_expert_model, mode="ar")
    with cpu_ops():
        for prompt, out in zip(PROMPTS, ar.tokens):
            assert out == greedy_reference(shared_expert_model, prompt, 14)
    ver = _decode(shared_expert_model, mode="verified", block_size=block_size)
    assert ver.tokens == ar.tokens


def test_kv_slot_reuse_and_compaction_do_not_change_tokens(model):
    ref = _decode(model, block_size=4, kv_slot_reuse=False)
    for kwargs in (dict(kv_slot_reuse=True), dict(kv_slot_reuse=True, kv_margin=0),
                   dict(kv_slot_reuse=False, kv_margin=0)):
        res = _decode(model, block_size=4, **kwargs)
        assert res.tokens == ref.tokens
        assert res.stats == ref.stats


def test_eager_attention_matches_sdpa(model):
    sdpa = _decode(model, block_size=2, attn_impl="sdpa")
    eager = _decode(model, block_size=2, attn_impl="eager")
    assert sdpa.tokens == eager.tokens


def test_stats_are_sane(model):
    for mode in ("ar", "verified"):
        res = _decode(model, mode=mode, block_size=2)
        for out, st in zip(res.tokens, res.stats):
            assert 1 <= st["nfes"] <= res.nfes
            assert st["tokens_per_forward"] >= 1.0
            assert st["tokens_per_forward"] == pytest.approx(len(out) / st["nfes"])
            assert 0.0 <= st["mean_accepted"] <= 2
            if mode == "ar":
                assert st["tokens_per_forward"] == 1.0 and st["mean_accepted"] == 0.0


def test_select_rows_drops_rows_in_place_layer_by_layer():
    from xllm.decoding.masked import _select_rows
    from xllm.modules.multihead_attention import PreallocatedKVCache

    g = torch.Generator().manual_seed(0)
    cache = [PreallocatedKVCache(capacity=16, k=torch.randn(3, 16, 1, 2, generator=g),
                                 v=torch.randn(3, 16, 1, 2, generator=g), count=5) for _ in range(4)]
    ref = [(c.k.clone(), c.v.clone(), c.k.untyped_storage().data_ptr()) for c in cache]
    lst = cache
    keep = torch.tensor([0, 2])
    _select_rows(cache, keep)
    assert cache is lst
    for c, (k, v, ptr) in zip(cache, ref):
        assert torch.equal(c.k, k[keep]) and torch.equal(c.v, v[keep])
        assert c.k.untyped_storage().data_ptr() == ptr


def test_padding_batch_runs_without_prompts(model):
    res = _decode(model, prompts=None, block_size=2)
    assert res.tokens == [] and res.stats == [] and res.nfes == 0


# --------------------------------------------------------------------------
# Oracle model: checks the decoder's masks / LoRA routing and gives partial
# draft acceptance, which random tiny weights essentially never do.
#
# Each cache slot stores (position, token, lora flag). A LoRA-off query must
# see exactly a contiguous LoRA-off prefix ending at itself and predicts
# base(prefix). A LoRA-on query at position p must see a contiguous LoRA-off
# prefix [0, L) plus only LoRA-on keys in [L, p]; it drafts the true greedy
# token at p + 1, corrupted at some positions. Any leak of draft/rejected KV,
# or LoRA on a committed token, trips an assertion or changes the output.
# --------------------------------------------------------------------------
def _base_next(tokens):
    h = 7
    for t in tokens:
        h = (h * 31 + t) % 1000003
    return h % VOCAB


def _oracle_greedy(prompt, max_gen_len, stops=(EOS,)):
    seq, out = list(prompt), []
    while len(out) < max_gen_len:
        t = _base_next(seq)
        out.append(t)
        seq.append(t)
        if t in stops:
            break
    return out


class OracleModel(nn.Module):
    num_layers = 1

    def __init__(self, corrupt_every=5):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.corrupt_every = corrupt_every
        self.output = lambda rows, _: rows

    def forward(self, tokens, multi_segments, cache, position_ids, attention_mask,
                lora_mask=None, return_hidden_states=False):
        (lc,) = cache
        bsz, slen = tokens.shape
        end = lc.count + slen
        kv_len = attention_mask.shape[-1]
        assert attention_mask.dtype == torch.bool and end <= kv_len <= lc.capacity
        k = lc.k if lc.k is not None else torch.zeros(bsz, lc.capacity, 1, 1, dtype=torch.long)
        v = lc.v if lc.v is not None else torch.zeros(bsz, lc.capacity, 1, 1, dtype=torch.long)
        lora = torch.zeros(bsz, slen, dtype=torch.long) if lora_mask is None else lora_mask.long()
        k[:, lc.count:end, 0, 0] = position_ids * 2 + lora
        v[:, lc.count:end, 0, 0] = tokens
        logits = torch.zeros(bsz, slen, VOCAB)
        for b in range(bsz):
            for q in range(slen):
                vis = attention_mask[b, 0, q].nonzero().flatten().tolist()
                assert vis, "fully masked query row"
                keys = sorted((int(k[b, s, 0, 0]) // 2, int(k[b, s, 0, 0]) % 2, int(v[b, s, 0, 0]))
                              for s in vis)
                p = int(position_ids[b, q])
                if len(keys) == 1 and lc.count + q in vis and p != 0:
                    continue  # unreal slot: attends only itself, output unused
                clean = [kk for kk in keys if kk[1] == 0]
                assert [kk[0] for kk in clean] == list(range(len(clean))), keys
                if not lora[b, q]:
                    assert len(clean) == len(keys) and clean[-1][0] == p, keys
                    logits[b, q, _base_next([kk[2] for kk in clean])] = 1
                    continue
                noisy = [kk for kk in keys if kk[1] == 1]
                L = len(clean)
                assert all(L <= kk[0] <= p for kk in noisy) and noisy[-1][0] == p, keys
                seq = [kk[2] for kk in clean]
                while len(seq) < p + 2:
                    seq.append(_base_next(seq))
                tok = seq[p + 1]
                if (p * 7 + 3) % self.corrupt_every == 0:
                    tok = (tok + 1) % VOCAB
                logits[b, q, tok] = 1
        # Hidden states == logits here; self.output is the identity.
        return logits, None, [replace(lc, k=k, v=v, count=end)]


ORACLE_PROMPTS = [[1, 5, 9, 13, 17, 21, 25], [1, 7, 3], [1, 40, 41, 42, 43, 44, 45, 46, 47], [1, 11]]


@pytest.mark.parametrize("block_size", [1, 2, 4, 8])
@pytest.mark.parametrize("reuse", [True, False])
def test_oracle_verified_is_lossless_and_accepts_drafts(block_size, reuse):
    model = OracleModel()
    res = masked_decode(model, ORACLE_PROMPTS, 40, eos_id=EOS, vocab_size=VOCAB,
                        block_size=block_size, kv_slot_reuse=reuse, kv_margin=0)
    expected = [_oracle_greedy(p, 40) for p in ORACLE_PROMPTS]
    assert res.tokens == expected
    ar = masked_decode(model, ORACLE_PROMPTS, 40, eos_id=EOS, vocab_size=VOCAB, mode="ar")
    assert ar.tokens == expected
    long_rows = [st for out, st in zip(res.tokens, res.stats) if len(out) > 10]
    assert long_rows
    for st in long_rows:
        assert st["mean_accepted"] > 0.5
        assert st["tokens_per_forward"] > 1.4
        assert st["mean_accepted"] <= block_size


def test_oracle_stop_token():
    model = OracleModel()
    full = [_oracle_greedy(p, 40) for p in ORACLE_PROMPTS]
    stop = next(t for t in full[0][3:] if t != EOS)
    res = masked_decode(model, ORACLE_PROMPTS, 40, eos_id=EOS, vocab_size=VOCAB,
                        block_size=4, stop_ids=(stop,))
    assert res.tokens == [_oracle_greedy(p, 40, stops=(EOS, stop)) for p in ORACLE_PROMPTS]
    assert res.tokens[0][-1] == stop


def test_registry_and_config_entry_point():
    assert set(DECODERS) == {"jacobi", "masked"}
    assert DECODERS["masked"][1] == ("tokens_per_forward", "mean_accepted")
    cfg = ValidConf(decoder="masked", draft_block_size=4, stop_token="5")
    tokenizer = SimpleNamespace(eos_id=EOS, vocab_size=VOCAB,
                                encode=lambda s, bos, eos: [1] + [3 + ord(ch) % 60 for ch in s])
    tokens, nfes, stats = masked_generate(cfg, OracleModel(), tokenizer, ["abc", "hello"], 256, 30)
    for prompt, out in zip(["abc", "hello"], tokens):
        assert out == _oracle_greedy(tokenizer.encode(prompt, True, False), 30, stops=(EOS, 5))
    assert len(stats) == 2 and nfes == max(s["nfes"] for s in stats)
    # Sampling is supported (lossless speculative sampling, tests/test_masked_sampling.py).
    ValidConf(decoder="masked", use_sampling=True, temperature=0.7, top_k=20, top_p=0.8)


# --------------------------------------------------------------------------
# Fixed output length and timing (speed benchmarks)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("mode,block_size", [("ar", 1), ("verified", 2), ("verified", 8)])
def test_oracle_ignore_eos_emits_exactly_max_gen_len(mode, block_size):
    stop = _oracle_greedy(ORACLE_PROMPTS[0], 40)[3]
    res = masked_decode(OracleModel(), ORACLE_PROMPTS, 37, eos_id=EOS, vocab_size=VOCAB,
                        mode=mode, block_size=block_size, stop_ids=(stop,), ignore_eos=True)
    assert res.tokens == [_oracle_greedy(p, 37, stops=()) for p in ORACLE_PROMPTS]
    assert all(len(out) == 37 for out in res.tokens)
    # Default: the stop token still ends row 0 early.
    res = masked_decode(OracleModel(), ORACLE_PROMPTS, 37, eos_id=EOS, vocab_size=VOCAB,
                        mode=mode, block_size=block_size, stop_ids=(stop,))
    assert res.tokens[0][-1] == stop and len(res.tokens[0]) <= 4


def test_ignore_eos_verified_matches_ar_on_tiny_mova(model):
    ar = _decode(model, mode="ar", ignore_eos=True, max_gen_len=20)
    ver = _decode(model, mode="verified", block_size=4, ignore_eos=True, max_gen_len=20)
    assert ver.tokens == ar.tokens
    assert all(len(out) == 20 for out in ver.tokens)


def test_timing_fields_are_ordered():
    res = masked_decode(OracleModel(), ORACLE_PROMPTS, 30, eos_id=EOS, vocab_size=VOCAB,
                        block_size=4)
    assert res.steps >= 1 and len(res.finish_times) == len(ORACLE_PROMPTS)
    assert 0.0 < res.prefill_time <= min(res.finish_times)
    assert max(res.finish_times) <= res.total_time
    assert masked_decode(OracleModel(), None, 30, eos_id=EOS, vocab_size=VOCAB).finish_times == []


def test_config_ignore_eos_reaches_the_decoder():
    assert ValidConf().ignore_eos is False
    cfg = ValidConf(decoder="masked", draft_block_size=4, stop_token="5", ignore_eos=True)
    tokenizer = SimpleNamespace(eos_id=EOS, vocab_size=VOCAB,
                                encode=lambda s, bos, eos: [1] + [3 + ord(ch) % 60 for ch in s])
    tokens, _, _ = masked_generate(cfg, OracleModel(), tokenizer, ["abc", "hello"], 256, 30)
    assert [len(t) for t in tokens] == [30, 30]


@pytest.mark.parametrize("mode,block_size", [("ar", 1), ("verified", 4)])
def test_on_tokens_streams_exactly_the_output(model, mode, block_size):
    got = [[] for _ in PROMPTS]
    calls = []
    res = _decode(model, mode=mode, block_size=block_size,
                  on_tokens=lambda i, new: (got[i].extend(new), calls.append(i)))
    assert got == res.tokens
    assert len(calls) >= len(PROMPTS)
    assert _decode(model, mode=mode, block_size=block_size).tokens == res.tokens


# --------------------------------------------------------------------------
# forced_tpf (arXiv 2609.04010 1K/8K throughput test)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("block_size,tpf", [(4, 3.0), (8, 3.54), (8, 9.0), (2, 1.0)])
@pytest.mark.parametrize("sampled", [False, True])
def test_forced_tpf_sets_tokens_per_step(model, block_size, tpf, sampled):
    gen = 200
    samp = dict(temperature=0.7, top_k=20, top_p=0.8, seed=3) if sampled else {}
    res = _decode(model, mode="verified", block_size=block_size, ignore_eos=True,
                  max_gen_len=gen, forced_tpf=tpf, **samp)
    assert all(len(out) == gen for out in res.tokens)
    # first token comes from prefill; step 1 has no drafts yet, so the schedule lags one step
    # and catches up (tokens per step <= bs + 1)
    import math
    lo = math.ceil((gen - 1) / tpf)
    assert lo <= res.steps <= lo + 2, (res.steps, lo)


def test_forced_tpf_off_is_unchanged(model):
    assert _decode(model, mode="verified", block_size=4).tokens == _decode(model, mode="ar").tokens


def test_forced_tpf_validation(model):
    with pytest.raises(ValueError):
        _decode(model, mode="ar", forced_tpf=2.0)
    with pytest.raises(ValueError):
        _decode(model, mode="verified", block_size=4, forced_tpf=5.5)
