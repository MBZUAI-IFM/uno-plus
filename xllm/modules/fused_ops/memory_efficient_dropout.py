from typing import Tuple, Optional

import torch
from torch.autograd.function import FunctionCtx


def _get_device_rng_state(device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "cpu":
        return torch.get_rng_state()
    raise RuntimeError(f"Unsupported dropout RNG device: {device}")


def _set_device_rng_state(state: torch.Tensor, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
        return
    if device.type == "cpu":
        torch.set_rng_state(state)
        return
    raise RuntimeError(f"Unsupported dropout RNG device: {device}")


def _dropout_from_rng_state(
    x: torch.Tensor,
    p: float,
    rng_state: torch.Tensor,
) -> torch.Tensor:
    generator = torch.Generator(device=x.device)
    generator.set_state(rng_state)
    noise = torch.empty_like(x)
    noise.bernoulli_(1 - p, generator=generator).div_(1 - p)
    return x * noise


class MemoryEfficientDropoutFunc(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        p: float = 0.0,
        training: bool = True
    ) -> torch.Tensor:

        y, rng_state = memory_efficient_dropout_fwd(x, p, training)
        ctx.rng_state = rng_state
        ctx.p = p
        return y

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        y_grad: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None]:

        rng_state = ctx.rng_state
        p = ctx.p
        x_grad = memory_efficient_dropout_bwd(y_grad, p, rng_state)
        return x_grad, None, None


memory_efficient_dropout = MemoryEfficientDropoutFunc.apply


class MemoryEfficientDropoutWithRNGStateFunc(torch.autograd.Function):
    """Memory-efficient dropout driven by an explicit, replayable RNG state."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        p: float,
        training: bool,
        rng_state: torch.Tensor,
    ) -> torch.Tensor:
        if p < 0.0 or p >= 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), but got {p}")

        ctx.p = p
        ctx.training = training
        ctx.rng_state = rng_state.clone() if training and p > 0 else None
        if not training or p == 0:
            return x
        return _dropout_from_rng_state(x, p, rng_state)

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        y_grad: torch.Tensor,
    ) -> Tuple[torch.Tensor, None, None, None]:
        if not ctx.training or ctx.p == 0:
            return y_grad, None, None, None
        return (
            _dropout_from_rng_state(y_grad, ctx.p, ctx.rng_state),
            None,
            None,
            None,
        )


memory_efficient_dropout_with_rng_state = MemoryEfficientDropoutWithRNGStateFunc.apply


def memory_efficient_dropout_fwd(
    x: torch.Tensor,
    p: float,
    training: bool,
    rng_state: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

    if p < 0.0 or p > 1.0:
        raise ValueError("dropout probability has to be between 0 and 1, " "but got {}".format(p))

    if not training or p == 0:
        return x, None

    if rng_state is None:
        rng_state = _get_device_rng_state(x.device)
        org_rng_state = None
    else:
        # set rng state to the specific state
        org_rng_state = _get_device_rng_state(x.device)
        _set_device_rng_state(rng_state, x.device)

    noise = torch.empty_like(x).bernoulli_(1 - p).div_(1 - p)
    y = x * noise

    if org_rng_state is None:
        return y, rng_state
    else:
        # reset the original rng state
        _set_device_rng_state(org_rng_state, x.device)
        return y, noise


def memory_efficient_dropout_bwd(
    y_grad: torch.Tensor,
    p: float,
    rng_state: Optional[torch.Tensor],
    noise: Optional[torch.Tensor] = None
) -> torch.Tensor:

    if p == 0:
        assert rng_state is None
        return y_grad

    # short-cut when noise mask has been provided.
    if noise is not None:
        x_grad = y_grad.mul(noise)
        return x_grad

    # set rng state to the state in fwd
    org_rng_state = _get_device_rng_state(y_grad.device)
    _set_device_rng_state(rng_state, y_grad.device)

    noise = torch.empty_like(y_grad)
    noise.bernoulli_(1 - p).div_(1 - p)
    x_grad = y_grad.mul(noise)

    # reset the original rng state
    _set_device_rng_state(org_rng_state, y_grad.device)

    return x_grad
