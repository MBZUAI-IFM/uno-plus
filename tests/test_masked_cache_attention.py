import pytest
import torch

from xllm.modules.multihead_attention import PreallocatedKVCache, _InnerAttention

from tiny_transformer import build_tiny_mova, cpu_ops

H, G, D = 4, 2, 8


def _attention():
    return _InnerAttention(H, G, D, rope_head_dim=0, dropout=0.0, efficient_attn=None).eval()


def _qkv(bsz, slen, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(bsz, slen, n * D, generator=g).to(dtype) for n in (H, G, G)]


def _prefill_mask(lengths, width):
    """Causal over each row's real prefix; padded rows/keys masked, diagonal kept."""
    p = max(lengths)
    real = torch.arange(p)[None] < torch.tensor(lengths)[:, None]
    m = torch.ones(p, p, dtype=torch.bool).tril()[None] & real[:, None, :] & real[:, :, None]
    m = m | torch.eye(p, dtype=torch.bool)[None]
    return torch.nn.functional.pad(m, (0, width - p))[:, None]


def _run(impl, steps, dtype=torch.float32, capacity=32):
    attn = _attention()
    cache = PreallocatedKVCache(capacity=capacity, impl=impl)
    outs = []
    with torch.no_grad():
        for (q, k, v), mask in steps:
            out, cache = attn(q.to(dtype), k.to(dtype), v.to(dtype), None, mask, None, cache=cache)
            outs.append(out)
    return outs, cache


def _two_steps(lengths=(5, 2, 7)):
    bsz, p = len(lengths), max(lengths)
    prefill = (_qkv(bsz, p, seed=1), _prefill_mask(lengths, 16))
    # Second forward: 3 new queries see each row's real prefix plus a causal window.
    real = torch.arange(p)[None] < torch.tensor(lengths)[:, None]
    win = torch.ones(3, 3, dtype=torch.bool).tril()
    m = torch.zeros(bsz, 3, 16, dtype=torch.bool)
    m[:, :, :p] = real[:, None, :]
    m[:, :, p:p + 3] = win
    return [prefill, (_qkv(bsz, 3, seed=2), m[:, None])]


def test_sdpa_matches_eager_including_padded_rows():
    steps = _two_steps()
    sdpa, sdpa_cache = _run("sdpa", steps)
    eager, eager_cache = _run("eager", steps)
    assert sdpa_cache.count == eager_cache.count == 10
    for a, b in zip(sdpa, eager):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sdpa_cache.k, eager_cache.k)


def test_batched_padded_rows_match_single_row_runs():
    lengths = (5, 2, 7)
    steps = _two_steps(lengths)
    batched, _ = _run("sdpa", steps)
    for row in range(len(lengths)):
        single_steps = [([t[row:row + 1] for t in qkv], m[row:row + 1]) for qkv, m in steps]
        single, _ = _run("sdpa", single_steps)
        n = lengths[row]
        torch.testing.assert_close(batched[0][row, :n], single[0][0, :n], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(batched[1][row], single[1][0], atol=1e-5, rtol=1e-5)


def test_low_precision_sdpa_close_to_fp32_eager():
    steps = _two_steps()
    eager, _ = _run("eager", steps)
    sdpa, _ = _run("sdpa", steps, dtype=torch.bfloat16)
    for a, b in zip(sdpa, eager):
        assert a.dtype == torch.bfloat16
        torch.testing.assert_close(a.float(), b, atol=5e-2, rtol=5e-2)


def test_rejects_mask_that_does_not_cover_the_write():
    attn = _attention()
    q, k, v = _qkv(1, 4)
    cache = PreallocatedKVCache(capacity=16, count=14)
    with pytest.raises(ValueError):
        attn(q, k, v, None, torch.ones(1, 1, 4, 16, dtype=torch.bool), None, cache=cache)
    with pytest.raises(ValueError):
        PreallocatedKVCache(capacity=20)


def test_gather_slots_compacts_rows():
    cache = PreallocatedKVCache(capacity=16, k=torch.arange(2 * 16.).view(2, 16, 1, 1),
                                v=torch.arange(2 * 16.).view(2, 16, 1, 1), count=6)
    order = torch.tensor([[0, 2, 5, 1, 3, 4], [1, 4, 0, 2, 3, 5]])
    cache = cache.gather_slots(order, 3)
    assert cache.count == 3
    assert cache.k[0, :3].flatten().tolist() == [0, 2, 5]
    assert cache.k[1, :3].flatten().tolist() == [17, 20, 16]


@pytest.mark.parametrize("keep", [[0, 2, 3], [3], [1, 2], [0, 1, 2, 3], []])
def test_select_rows_in_place_matches_index_select(keep):
    g = torch.Generator().manual_seed(0)
    k = torch.randn(4, 16, 2, 3, generator=g)
    v = torch.randn(4, 16, 2, 3, generator=g)
    ref_k, ref_v = k.clone(), v.clone()
    index = torch.tensor(keep, dtype=torch.long)
    cache = PreallocatedKVCache(capacity=16, k=k, v=v, count=7)
    out = cache.select_rows(index)
    torch.testing.assert_close(out.k, ref_k.index_select(0, index), rtol=0, atol=0)
    torch.testing.assert_close(out.v, ref_v.index_select(0, index), rtol=0, atol=0)
    assert out.count == 7 and out.capacity == 16
    # No new buffer: the kept rows are a view of the original storage.
    assert out.k.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
    assert out.v.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()


def test_select_rows_then_forward_matches_fresh_cache():
    """A cache whose rows were dropped in place keeps working for later writes."""
    lengths = (5, 2, 7)
    steps = _two_steps(lengths)
    full, _ = _run("sdpa", steps)
    attn = _attention()
    keep = torch.tensor([0, 2])
    with torch.no_grad():
        (q, k, v), mask = steps[0]
        _, cache = attn(q, k, v, None, mask, None, cache=PreallocatedKVCache(capacity=32))
        cache = cache.select_rows(keep)
        (q, k, v), mask = steps[1]
        out, cache = attn(q[keep], k[keep], v[keep], None, mask[keep], None, cache=cache)
    torch.testing.assert_close(out, full[1][keep], atol=1e-6, rtol=1e-6)
    assert cache.k.shape[0] == 2 and cache.count == 10


@pytest.mark.parametrize("impl", ["sdpa", "eager"])
def test_model_with_preallocated_cache_matches_uncached_forward(impl):
    model = build_tiny_mova()
    tokens = torch.randint(3, 64, (2, 9), generator=torch.Generator().manual_seed(3))
    with cpu_ops(), torch.no_grad():
        ref, _, _ = model(tokens, False)
        cache = [PreallocatedKVCache(capacity=16, impl=impl) for _ in range(model.num_layers)]
        outs = []
        for s, e in ((0, 6), (6, 9)):
            mask = torch.ones(e, e, dtype=torch.bool).tril()[s:e]
            mask = torch.nn.functional.pad(mask, (0, 16 - e))[None, None].expand(2, 1, -1, -1)
            pos = torch.arange(s, e)[None].expand(2, -1)
            out, _, cache = model(tokens[:, s:e], False, cache=cache, position_ids=pos,
                                  attention_mask=mask.contiguous())
            outs.append(out)
    assert all(c.count == 9 for c in cache)
    torch.testing.assert_close(torch.cat(outs, 1), ref, atol=1e-5, rtol=1e-5)
