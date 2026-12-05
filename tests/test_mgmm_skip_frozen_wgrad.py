"""XLLM_MGMM_SKIP_FROZEN_WGRAD: frozen grouped-GEMM weights skip the wgrad GEMM, input grads unchanged."""

import pytest
import torch

import importlib

mgmm_mod = importlib.import_module("xllm.modules.fused_ops.mgmm.multi_group_matmul")


def _reference(x, w, g, group_sizes):
    gx = torch.zeros_like(x)
    gw = torch.zeros_like(w)
    offset = 0
    for i, n in enumerate(group_sizes):
        gi, xi = g[offset:offset + n], x[offset:offset + n]
        gx[offset:offset + n] = gi @ w[i]
        gw[i] = gi.t() @ xi
        offset += n
    return gx, gw


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("w_requires_grad", [False, True])
def test_mgmm_backward_with_and_without_skip(monkeypatch, skip, w_requires_grad):
    monkeypatch.setattr(mgmm_mod, "SKIP_FROZEN_WGRAD", skip)
    calls = []
    real = mgmm_mod._multi_group_matmul

    def spy(inp1, inp2, inp3, group_sizes, transpose, backend):
        calls.append(inp3 is not None)
        return real(inp1, inp2, inp3, group_sizes, transpose, backend)

    monkeypatch.setattr(mgmm_mod, "_multi_group_matmul", spy)
    torch.manual_seed(0)
    group_sizes = [3, 0, 5, 2]
    x = torch.randn(10, 8, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 6, 8, dtype=torch.float64, requires_grad=w_requires_grad)
    y = mgmm_mod.mgmm(x, w, group_sizes, True, "sequential")
    g = torch.randn_like(y)
    y.backward(g)
    gx, gw = _reference(x.detach(), w.detach(), g, group_sizes)
    torch.testing.assert_close(x.grad, gx)
    if w_requires_grad:
        torch.testing.assert_close(w.grad, gw)
    else:
        assert w.grad is None
    # forward call, then backward call: wgrad computed unless skipped for a frozen weight
    assert calls == [False, w_requires_grad or not skip]
