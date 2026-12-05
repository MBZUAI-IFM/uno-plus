"""GPU regression: q/k RMSNorm with near-zero gains under bf16 compute.

xLLM stores norm gains as ``gain - 1``. Qwen3-30B-A3B has k_norm gains down to
~1e-5; in bf16 ``(1e-5 - 1)`` rounds to ``-1`` and the effective gain becomes
exactly 0. The memory-efficient backward reconstructs the input as ``y / gain``
and returns inf/NaN gradients (found as NaN grad norms at step 1 of the
Qwen3-MoE trainer smoke). ``memory_efficient=False`` (what
``qknorm_memory_efficient=False`` selects) saves the input and stays finite.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _norm(memory_efficient: bool):
    from xllm.modules.rms_norm import GroupRMSNorm

    heads, head_dim = 4, 128
    norm = GroupRMSNorm(heads * head_dim, num_groups=heads, elementwise_affine=True,
                        eps=1e-6, memory_efficient=memory_efficient).cuda()
    gains = torch.linspace(0.5, 3.0, heads * head_dim)
    gains[::37] = 9.5e-6  # Qwen3-like near-zero gains
    with torch.no_grad():
        norm.weight.copy_(gains - 1.0)  # xLLM storage
    return norm.to(torch.bfloat16)  # FSDP mixed precision computes with bf16 params


@pytest.mark.parametrize("memory_efficient", [False, True])
def test_qknorm_small_gain_backward(memory_efficient):
    torch.manual_seed(0)
    norm = _norm(memory_efficient)
    x = torch.randn(3, 64, 4 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = norm(x)
    y.float().square().sum().backward()
    finite = bool(torch.isfinite(x.grad).all())
    if memory_efficient:
        # Documents the failure mode the Qwen3 recipe avoids.
        assert not finite
    else:
        assert finite
        assert torch.isfinite(norm.weight.grad).all()
