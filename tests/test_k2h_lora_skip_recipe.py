"""LoRA layer skipping on the K2-Horizon-375B recipe: tied direct+routed shared LoRA on all
projections, plus the rectifier. Skipped layers carry no adapter at all (no tied modules, no
routed-expert adapter) and stay fully frozen; the other layers and the rectifier are unchanged."""

import torch

from tiny_transformer import build_tiny_mova, cpu_ops
from xllm.lora_sharded import SharedLoRAExpert, TiedDirectExpertLoRA

K2MOE = dict(num_values=0, num_activated_values=0, head_dim=8, rope_head_dim=4, apply_attn_gate=False)
RECIPE = dict(lora_targets="wq,wk,wv,wo,fc1,fc2,fc3,experts", lora_expert_mode="shared",
              lora_tie_direct_routed=True, rectifier_type="vanilla", rectifier_rank=8)


def _build(skip):
    return build_tiny_mova(**K2MOE, **RECIPE, lora_skip_layer_ids=skip)


def test_skipped_moe_layer_has_no_adapter_and_is_frozen():
    model = _build("1")  # layer 0 dense, layers 1-2 MoE; skip the first MoE layer
    skipped, kept = model.layers[1], model.layers[2]
    assert not any("lora" in n for n, _ in skipped.named_parameters())
    assert not any(p.requires_grad for p in skipped.parameters())
    assert not any(isinstance(m, (TiedDirectExpertLoRA, SharedLoRAExpert)) for m in skipped.modules())
    assert isinstance(kept.moe.experts, SharedLoRAExpert)
    assert all(type(getattr(kept.moe, a)).__name__ == "TiedDirectExpertLoRA" for a in ("fc1", "fc2", "fc3"))
    assert model.lora_summary["skipped_layers"] == [1]
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert {"rectifier.markov_w1.weight", "rectifier.markov_w2.weight"} <= trainable
    assert not any(n.startswith("layers.1.") for n in trainable)


def test_skip_only_removes_the_skipped_layers_adapters():
    full = {n for n, p in _build("").named_parameters() if p.requires_grad}
    skip = {n for n, p in _build("0,2").named_parameters() if p.requires_grad}
    assert skip == {n for n in full if not n.startswith(("layers.0.", "layers.2."))}


def test_forward_backward_with_skipped_layers():
    model = _build("0,2")
    tokens = torch.tensor([[1, 5, 9, 12, 3, 7]])
    with cpu_ops(), torch.enable_grad():
        logits, _, _ = model(tokens, False)
        logits.float().pow(2).sum().backward()
    # The rectifier only enters the trainer's TV loss, not a plain model forward.
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad and not n.startswith("rectifier.")}
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert model.rectifier.markov_w1.weight.grad is None
    assert any(n.startswith("layers.1.moe.experts.lora") and g.abs().max() > 0 for n, g in grads.items())
