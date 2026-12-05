"""GPU regression: the TE grouped GEMM must handle strided inputs, and the routed
experts with shared LoRA (zero B) must equal the LoRA-disabled path on the TE backend.

Before the fix, NormalizedMoE handed the experts a view with row stride D + 1
(the LoRA-mask column stripped off) and TE read it as dense rows, so any
LoRA-masked forward on ``moe_expert_backend=te`` produced garbage (found by the
Qwen3-30B-A3B trainer smoke: clean half != base, NaN gradients at step 1).
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _te_available() -> bool:
    try:
        import xllm_extension  # noqa: F401
        from xllm_extension import te  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _te_available(), reason="needs the xllm TE extension")
@pytest.mark.skipif(os.environ.get("MOVA_GROUPED_MM", "0") == "1", reason="GROUPED_MM forces the torch backend")
def test_te_mgmm_strided_input_matches_sequential():
    from xllm.modules.fused_ops import mgmm

    torch.manual_seed(0)
    dev = torch.device("cuda")
    sizes = [5, 0, 17, 10]
    n, d, m = sum(sizes), 64, 32
    x_full = torch.randn(n, d + 1, device=dev, dtype=torch.bfloat16)
    weight = (0.1 * torch.randn(len(sizes), m, d, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    grad = torch.randn(n, m, device=dev, dtype=torch.bfloat16)

    x_te = x_full[:, :-1].detach().requires_grad_(True)
    assert not x_te.is_contiguous()
    y_te = mgmm(x_te, weight, sizes, True, "te")
    y_te.backward(grad)
    gx_te, gw_te = x_te.grad.clone(), weight.grad.clone()

    weight.grad = None
    x_ref = x_full[:, :-1].contiguous().detach().requires_grad_(True)
    y_ref = mgmm(x_ref, weight, sizes, True, "sequential")
    y_ref.backward(grad)
    torch.testing.assert_close(y_te.float(), y_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gx_te.float(), x_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gw_te.float(), weight.grad.float(), rtol=2e-2, atol=5e-2)


@pytest.mark.skipif(not _te_available(), reason="needs the xllm TE extension")
@pytest.mark.skipif(os.environ.get("MOVA_GROUPED_MM", "0") == "1", reason="GROUPED_MM forces the torch backend")
def test_te_moe_shared_lora_zero_b_matches_disabled():
    from torch import nn
    from xllm.lora import disable_lora, lora_runtime
    from xllm.lora_sharded import SharedLoRAExpert
    from xllm.modules.moe.moe import NormalizedMoE

    class _IdentityNorm(nn.Module):
        gather_input = False

        def forward(self, x):
            return x

    torch.manual_seed(0)
    dev = torch.device("cuda")
    moe = NormalizedMoE(64, 32, 8, 2, num_shared_experts=0, expert_backend="te",
                        router_score_func="softmax", init_mode="he").to(dev, torch.bfloat16)
    moe.norm = _IdentityNorm()
    moe.requires_grad_(False)
    moe.experts = SharedLoRAExpert(moe.experts, rank=4, alpha=8.0, dropout=0.0).to(dev, torch.bfloat16)
    x = torch.randn(2, 48, 64, device=dev, dtype=torch.bfloat16)
    residual = torch.zeros_like(x)
    mask = (torch.rand(2, 48, device=dev) > 0.5).float()
    with torch.no_grad():
        with lora_runtime(moe, mask=mask):
            masked, _ = moe(x, residual)
        with disable_lora(moe):
            base, _ = moe(x, residual)
    # B == 0: the adapter adds exactly nothing, whatever the mask.
    torch.testing.assert_close(masked.float(), base.float(), rtol=0.0, atol=1e-2)
