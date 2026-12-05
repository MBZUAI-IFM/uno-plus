"""MOVA_CLIP_FOREACH: foreach gradient norm equals the torch FSDP helper."""

import pytest
import torch
from torch import nn

import xllm.distributed.fully_sharded_data_parallel as xfsdp


@pytest.mark.parametrize("norm_type", [2.0, 1.0])
def test_foreach_grad_norm_matches_torch_helper(monkeypatch, norm_type):
    torch.manual_seed(0)
    params = [nn.Parameter(torch.randn(*shape)) for shape in [(7, 3), (0,), (5,), (2, 2, 2)]]
    frozen = nn.Parameter(torch.randn(4), requires_grad=False)  # no .grad: skipped
    for p in params:
        p.grad = torch.randn_like(p)
    zero = torch.tensor(0.0)
    ref = xfsdp._torch_get_grad_norm(params + [frozen], norm_type, zero, torch.device("cpu"))
    got = xfsdp._foreach_get_grad_norm(params + [frozen], norm_type, zero, torch.device("cpu"))
    torch.testing.assert_close(got, ref, rtol=1e-6, atol=0)
    monkeypatch.setattr(xfsdp, "CLIP_FOREACH", True)
    torch.testing.assert_close(xfsdp._get_grad_norm(params, norm_type, zero, torch.device("cpu")), ref,
                               rtol=1e-6, atol=0)
    assert xfsdp._foreach_get_grad_norm([frozen], norm_type, zero, torch.device("cpu")) is zero
