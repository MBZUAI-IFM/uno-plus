import torch

from xllm.lora import disable_lora

from tiny_transformer import build_tiny_mova, cpu_ops


def _empty_cache(model):
    return [(None, None, 0) for _ in range(model.num_layers)]


def test_mova_discard_kv_length_drops_rejected_tokens():
    model = build_tiny_mova()
    torch.manual_seed(1)
    prompt = torch.randint(3, 64, (2, 5))
    guess = torch.randint(3, 64, (2, 3))
    nxt = torch.randint(3, 64, (2, 2))
    with cpu_ops(), torch.no_grad():
        # Jacobi-style: append 3 guesses, keep only the first, then append 2 more.
        cache = _empty_cache(model)
        _, _, cache = model(prompt, False, cache=cache)
        _, _, cache = model(guess, False, cache=cache)
        logits, _, cache = model(nxt, False, cache=cache, discard_kv_length=2)

        ref = _empty_cache(model)
        _, _, ref = model(torch.cat([prompt, guess[:, :1]], 1), False, cache=ref)
        ref_logits, _, ref = model(nxt, False, cache=ref)

    assert model.layers[1].__class__.__name__ == "TransformerMoVABlock"
    for (k, v, count), (rk, rv, rcount) in zip(cache, ref):
        assert count == rcount == 8
        assert k.shape[1] == rk.shape[1] == 8
        torch.testing.assert_close(k, rk, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v, rv, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)


def test_layerwise_ckpt_honours_lora_mask_without_grad():
    model = build_tiny_mova(layerwise_ckpt=True)
    torch.manual_seed(2)
    tokens = torch.randint(3, 64, (2, 6))
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[1] = True
    with cpu_ops(), torch.no_grad():
        masked, _, _ = model(tokens, False, lora_mask=mask)
        full_lora, _, _ = model(tokens, False)
        with disable_lora(model):
            base, _, _ = model(tokens, False)
    assert not torch.allclose(full_lora[0], base[0])
    torch.testing.assert_close(masked[0], base[0])
    torch.testing.assert_close(masked[1], full_lora[1])
