import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim,
        max_positions,
        base,
        *,
        rope_type="default",
        scaling_factor=1.0,
        original_max_position_embeddings=0,
        attention_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        truncate=True,
    ):
        super().__init__()
        assert embed_dim % 2 == 0
        if rope_type not in ("default", "yarn"):
            raise ValueError(f"Unsupported rope_type: {rope_type}")
        if rope_type == "yarn":
            if scaling_factor <= 1.0:
                raise ValueError("YaRN scaling_factor must be greater than one")
            if original_max_position_embeddings <= 0:
                raise ValueError("YaRN original_max_position_embeddings must be positive")
            if attention_factor <= 0:
                raise ValueError("YaRN attention_factor must be positive")
        self.embed_dim = embed_dim
        self.max_positions = max_positions
        self.base = base
        self.rope_type = rope_type
        self.scaling_factor = float(scaling_factor)
        self.original_max_position_embeddings = int(original_max_position_embeddings)
        self.attention_factor = float(attention_factor)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self.truncate = bool(truncate)
        self.freqs: Optional[torch.Tensor] = None
        self.freqs_cis: Optional[torch.Tensor] = None

    def _precompute_freqs(self, device: torch.device):
        dimensions = torch.arange(0, self.embed_dim, 2, dtype=torch.float32, device=device)
        position_frequencies = self.base ** (dimensions / self.embed_dim)
        if self.rope_type == "default":
            return 1.0 / position_frequencies

        inverse_extrapolation = 1.0 / position_frequencies
        inverse_interpolation = 1.0 / (self.scaling_factor * position_frequencies)

        def correction_dimension(num_rotations: float) -> float:
            return (
                self.embed_dim
                * math.log(
                    self.original_max_position_embeddings / (num_rotations * 2.0 * math.pi)
                )
                / (2.0 * math.log(self.base))
            )

        low = correction_dimension(self.beta_fast)
        high = correction_dimension(self.beta_slow)
        if self.truncate:
            low = math.floor(low)
            high = math.ceil(high)
        low = max(low, 0)
        high = min(high, self.embed_dim - 1)
        if low == high:
            high += 0.001

        ramp = torch.arange(
            self.embed_dim // 2, dtype=torch.float32, device=device
        )
        ramp = torch.clamp((ramp - low) / (high - low), 0.0, 1.0)
        extrapolation_factor = 1.0 - ramp
        return (
            inverse_interpolation * (1.0 - extrapolation_factor)
            + inverse_extrapolation * extrapolation_factor
        )

    @torch.no_grad()
    def _precompute_until(self, max_positions: int, device: torch.device):
        assert self.max_positions <= max_positions
        self.max_positions = max_positions
        if self.freqs is None or self.freqs.device != device:
            self.freqs = self._precompute_freqs(device)
        # C
        t = torch.arange(max_positions, dtype=torch.float32, device=device)
        # C x D/2
        freqs = torch.outer(t, self.freqs)
        magnitude = torch.full_like(freqs, self.attention_factor)
        freqs_cis = torch.polar(magnitude, freqs)  # complex64
        return freqs_cis

    def get_freqs_cis(self, start: int, end: int, device: torch.device) -> torch.Tensor:
        if self.freqs_cis is None or self.freqs_cis.device != device:
            self.freqs_cis = self._precompute_until(self.max_positions, device)
        if end > self.freqs_cis.shape[0]:
            warnings.warn('Extending rotary range from {} to {}'.format(self.max_positions, end))
            self.freqs_cis = self._precompute_until(end, device)
        return self.freqs_cis[start:end]  # type: ignore

    def get_freqs_cis_by_position_ids(self, position_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        if position_ids.numel() == 0:
            return torch.empty(
                *position_ids.shape,
                self.embed_dim // 2,
                dtype=torch.complex64,
                device=device,
            )

        max_position = int(position_ids.max().item()) + 1
        freqs_cis = self.get_freqs_cis(0, max_position, device)
        flat_position_ids = position_ids.reshape(-1).to(device=device, dtype=torch.long)
        return freqs_cis.index_select(0, flat_position_ids).view(*position_ids.shape, -1)

    def forward(self, xq, xk, start: int):
        # B x C x N x  D
        seq_len = xq.shape[1]
        freqs_cis = self.get_freqs_cis(start, start + seq_len, xq.device)
        return apply_rotary_embeddings(xq, xk, freqs_cis=freqs_cis, backward=False)

    def extra_repr(self) -> str:
        return (
            "dim={}, max positions={}, base={:.1f}, rope_type={}, scaling_factor={}, "
            "attention_factor={}".format(
                self.embed_dim,
                self.max_positions,
                self.base,
                self.rope_type,
                self.scaling_factor,
                self.attention_factor,
            )
        )


def apply_rotary_embedding(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    backward: bool,
) -> torch.Tensor:
    """
    If backward=False:
        - inputs: x
        - outputs: x_out
    If backward=True:
        - inputs: grad_x_out
        - outputs: grad_x
    """
    if backward:
        freqs_cis = freqs_cis.conj()

    # B x C x N x D/2
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    # Sequential RoPE uses C x D/2; explicit position_ids use B x C x D/2.
    freqs_cis = freqs_cis.unsqueeze(1) if freqs_cis.dim() == 2 else freqs_cis.unsqueeze(2)
    x_out = torch.view_as_real(x_ * freqs_cis).flatten(3)
    return x_out.type_as(x)


def apply_rotary_embeddings(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    backward: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    If backward=False:
        - inputs: (xq, xk)
        - outputs: (xq_out, xk_out)
    If backward=True:
        - inputs: (grad_xq_out, grad_xk_out)
        - outputs: (grad_xq, grad_xk)
    """
    if backward:
        freqs_cis = freqs_cis.conj()

    # B x C x N x D/2
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # Sequential RoPE uses C x D/2; explicit position_ids use B x C x D/2.
    freqs_cis = freqs_cis.unsqueeze(1) if freqs_cis.dim() == 2 else freqs_cis.unsqueeze(2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
