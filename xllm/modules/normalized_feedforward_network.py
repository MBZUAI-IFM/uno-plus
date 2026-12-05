from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from xllm.modules.model_parallel import (
    RowParallelLinear,
    ColumnParallelLinear,
    gather_copy_model_parallel_region
)
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.layer_norm import GroupLayerNorm
from xllm.modules.rms_norm import GroupRMSNorm
from xllm.utils import get_init_fn


class NormalizedFeedForwardNetwork(nn.Module):
    def __init__(
        self,
        model_dim: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        swiglu: bool = False,
        norm_num_groups: int = 1,
        norm_affine: bool = True,
        norm_eps: float = 1e-6,
        memory_efficient_norm: bool = False,
        apply_rmsnorm: bool = False,
        rescale: Optional[float] = None,
        init_mode: str = 'gaussian',
        init_std: Optional[float] = None,
        ffn_chunk_size: int = 0,
    ):
        super().__init__()

        self.model_dim = model_dim
        self.hidden_dim = ffn_hidden_dim
        self.dropout = dropout
        self.hidden_dropout = hidden_dropout
        self.swiglu = swiglu
        self.rescale_init = rescale
        self.init_mode = init_mode
        self.init_std = init_std
        self.ffn_chunk_size = ffn_chunk_size

        norm_cls = GroupRMSNorm if apply_rmsnorm else GroupLayerNorm
        self.norm = norm_cls(
            model_dim,
            num_groups=norm_num_groups,
            elementwise_affine=norm_affine,
            eps=norm_eps,
            memory_efficient=memory_efficient_norm
        )

        # layers
        self.fc1 = ColumnParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=model_dim, std=init_std),
        )
        self.fc2 = RowParallelLinear(
            ffn_hidden_dim,
            model_dim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=get_init_fn(init_mode, dim=ffn_hidden_dim, std=init_std),
        )
        self.fc3 = ColumnParallelLinear(
            model_dim,
            ffn_hidden_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=get_init_fn(init_mode, dim=model_dim, std=init_std),
        ) if self.swiglu else None

        if rescale is None:
            self.register_parameter('alpha', None)
        else:
            assert rescale > 0., 'Layer scale init value should be positive.'
            self.alpha = nn.Parameter(torch.full((model_dim,), rescale))

    def rescale(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.alpha is None else (self.alpha * x)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            hidden = F.silu(self.fc1(x)) * self.fc3(x)
            hidden = memory_efficient_dropout(hidden, self.hidden_dropout, self.training)
        else:
            hidden = F.silu(self.fc1(x))
            hidden = memory_efficient_dropout(hidden, self.hidden_dropout, self.training)

        return self.fc2(hidden)

    def forward(self, x, residual):
        # B x L x D
        x = self.norm(x)
        if not self.norm.gather_input:
            x = gather_copy_model_parallel_region(x)

        chunk_size = self.ffn_chunk_size
        if chunk_size > 0 and x.size(1) > chunk_size:
            y = torch.cat(
                [self._ffn(x[:, start:start + chunk_size]) for start in range(0, x.size(1), chunk_size)],
                dim=1,
            )
        else:
            y = self._ffn(x)

        y = memory_efficient_dropout(y, self.dropout, self.training)
        # residual
        out = self.rescale(y) + residual

        return out

    def extra_repr(self) -> str:
        return 'dim={}, hdim={}, swiglu={}, init={} ({}), rescale={}'.format(
            self.model_dim, self.hidden_dim, self.swiglu, self.init_mode, self.init_std, self.rescale_init
        )
