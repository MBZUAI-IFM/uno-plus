"""Tiny CPU MoVA Transformer with LoRA, shared by the decoding tests.

The only CUDA-only op on the forward path of a non-fused, ``efficient_attn=None``
model is the group RMSNorm extension kernel; ``cpu_ops()`` swaps it for a
reference torch implementation for the duration of a test.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import torch

import xllm.modules.rms_norm as rms_norm
from xllm.config import ModelConf
from xllm.models.transformer import Transformer

VOCAB = 64
BOS, EOS, PAD = 1, 2, 0


def _cpu_group_rms_norm(x, weight, num_groups, eps, memory_efficient=False):
    shape = x.shape
    xg = x.float().reshape(*shape[:-1], num_groups, shape[-1] // num_groups)
    y = (xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps)).reshape(shape)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


@contextlib.contextmanager
def cpu_ops():
    with patch.object(rms_norm, "group_rms_norm", _cpu_group_rms_norm):
        yield


def build_tiny_mova(seed: int = 0, lora_std: float = 0.3, **overrides) -> Transformer:
    """3 layers (1 dense + 2 MoVA), GQA 4/2 heads, LoRA rank 4 with nonzero B."""
    kwargs = dict(
        arch="transformer", num_layers=3, num_dense_layers=1, model_dim=32,
        num_heads=4, num_kv_heads=2, head_dim=8, ffn_hidden_dim=64, swiglu=True,
        num_values=4, num_activated_values=2, num_experts=4, num_activated_experts=2,
        num_shared_experts=1, expert_inter_dim=16, apply_rmsnorm=True, vocab_size=VOCAB,
        chunk_size=16, lora_rank=4, lora_alpha=8.0, init_mode="he", rope_base=10000,
    )
    kwargs.update(overrides)
    torch.manual_seed(seed)
    model = Transformer(ModelConf(**kwargs), SimpleNamespace(
        bos_id=BOS, eos_id=EOS, pad_id=PAD, vocab_size=VOCAB))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.normal_(0.0, lora_std)
    return model.eval()


def greedy_reference(model, prompt, max_gen_len, stop_ids=(EOS,)):
    """Base-model greedy decoding without a KV cache: one full forward per token."""
    from xllm.lora import disable_lora

    tokens = list(prompt)
    out = []
    with torch.no_grad(), disable_lora(model):
        for _ in range(max_gen_len):
            logits, _, _ = model(torch.tensor([tokens]), False)
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            tokens.append(nxt)
            if nxt in stop_ids:
                break
    return out
