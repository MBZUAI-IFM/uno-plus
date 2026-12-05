"""Tensor-parallel layout of the rectifier: TP shards must reproduce the TP=1 head."""

import hashlib

import pytest
import torch

from xllm.lora_checkpoint import is_adapter_key, is_lora_key
from xllm.lora_state_dict import _default_keep
from xllm.modules.rectifier import RectifierHead


def _old_seeded_init(shape, seed, name):
    # The pre-TP initialisation, kept here verbatim to pin backward compatibility.
    param_seed = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little") % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(param_seed)
    value = torch.empty(shape, dtype=torch.float32, device="cpu")
    torch.nn.init.normal_(value, std=0.02, generator=generator)
    return value


@pytest.mark.parametrize("head_type", ["vanilla", "gated"])
def test_tp1_init_is_unchanged(head_type):
    head = RectifierHead(vocab_size=12, hidden_size=5, rank=4, head_type=head_type, seed=7)
    explicit = RectifierHead(vocab_size=12, hidden_size=5, rank=4, head_type=head_type, seed=7, tp_rank=0, tp_size=1)
    for name, parameter in head.named_parameters():
        assert torch.equal(parameter, dict(explicit.named_parameters())[name])
        if name.endswith("bias"):
            assert torch.count_nonzero(parameter) == 0
        else:
            assert torch.equal(parameter, _old_seeded_init(parameter.shape, 7, name)), name
    assert head.markov_w2.weight.shape == (12, 4)


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("head_type", ["vanilla", "gated"])
def test_tp_shards_reproduce_full_head(head_type, tp):
    vocab = 24  # divisible by every TP size tested (K2-Horizon-375B: 250624 / 8 = 31328)
    full = RectifierHead(vocab_size=vocab, hidden_size=5, rank=4, head_type=head_type, seed=7)
    shards = [
        RectifierHead(vocab_size=vocab, hidden_size=5, rank=4, head_type=head_type, seed=7, tp_rank=r, tp_size=tp)
        for r in range(tp)
    ]
    torch.testing.assert_close(torch.cat([s.markov_w2.weight for s in shards]), full.markov_w2.weight, rtol=0, atol=0)
    for shard in shards:
        assert shard.markov_w2.weight.shape == (vocab // tp, 4)
        replicated = {id(p) for p in shard.tp_replicated_parameters()}
        for name, parameter in shard.named_parameters():
            if name == "markov_w2.weight":
                assert id(parameter) not in replicated
            else:
                assert id(parameter) in replicated
                torch.testing.assert_close(parameter, dict(full.named_parameters())[name], rtol=0, atol=0)

    previous_ids = torch.tensor([0, 3, 11, 23])
    hidden = torch.randn(4, 5)
    # Same parameters; a narrower fp32 GEMM may sum in another order, so not bitwise.
    torch.testing.assert_close(torch.cat([s(hidden, previous_ids) for s in shards], dim=-1), full(hidden, previous_ids))


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("head_type", ["vanilla", "gated"])
def test_summed_shard_gradients_match_full(head_type, tp):
    # A loss that is a sum over vocabulary shards (like the vocab-parallel TV):
    # summing the replicated parameters' gradients over the shards gives the
    # full gradient, and the W2 shard gradients are the full W2 gradient's rows.
    vocab = 24
    width = vocab // tp
    full = RectifierHead(vocab_size=vocab, hidden_size=5, rank=4, head_type=head_type, seed=7).double()
    shards = [
        RectifierHead(vocab_size=vocab, hidden_size=5, rank=4, head_type=head_type, seed=7, tp_rank=r, tp_size=tp).double()
        for r in range(tp)
    ]
    previous_ids = torch.tensor([0, 3, 11, 23, 3])
    hidden = torch.randn(5, 5, dtype=torch.float64)
    weights = torch.randn(5, vocab, dtype=torch.float64)

    (full(hidden, previous_ids).tanh() * weights).sum().backward()
    for rank, shard in enumerate(shards):
        (shard(hidden, previous_ids).tanh() * weights[:, rank * width:(rank + 1) * width]).sum().backward()

    torch.testing.assert_close(torch.cat([s.markov_w2.weight.grad for s in shards]), full.markov_w2.weight.grad)
    for name, parameter in full.named_parameters():
        if name == "markov_w2.weight":
            continue
        summed = sum(dict(s.named_parameters())[name].grad for s in shards)
        torch.testing.assert_close(summed, parameter.grad)


def test_rejects_vocab_not_divisible_by_tp():
    with pytest.raises(ValueError):
        RectifierHead(vocab_size=13, hidden_size=5, rank=4, tp_rank=0, tp_size=2)
    with pytest.raises(ValueError):
        RectifierHead(vocab_size=12, hidden_size=5, rank=4, tp_rank=2, tp_size=2)


def test_adapter_keys_cover_lora_and_heads_only():
    lora = "layers.0.attention.wq.lora_a"
    assert is_lora_key(lora) and is_adapter_key(lora) and _default_keep(lora)
    for head in ("rectifier.markov_w1.weight", "rectifier.markov_w2.weight", "confidence_head.proj.weight"):
        assert not is_lora_key(head) and is_adapter_key(head) and _default_keep(head)
    for base in ("layers.0.attention.wq.base_layer.weight", "output.output.weight", "embed.weight"):
        assert not is_adapter_key(base) and not _default_keep(base)


def test_k2moe_tiny_model_with_tied_lora_and_rectifier():
    """375B-style model (no value experts) with tied shared LoRA and the rectifier: both build,
    the rectifier is a trainable adapter head kept in LoRA-only checkpoints."""
    from tiny_transformer import build_tiny_mova

    model = build_tiny_mova(
        num_values=0, num_activated_values=0, head_dim=8, rope_head_dim=4, apply_attn_gate=False,
        lora_targets="wq,wk,wv,wo,fc1,fc2,fc3,experts", lora_expert_mode="shared",
        lora_tie_direct_routed=True, rectifier_type="vanilla", rectifier_rank=8,
    )
    assert model.rectifier is not None
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert {"rectifier.markov_w1.weight", "rectifier.markov_w2.weight"} <= set(names)
    assert all(is_adapter_key(n) for n in names)
