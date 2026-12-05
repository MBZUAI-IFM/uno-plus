from dataclasses import dataclass, replace
from typing import Optional, Tuple, Any
import math
import os
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .rms_norm import GroupRMSNorm
from xllm.distributed import (
    get_model_parallel_world_size,
    get_context_parallel_rank,
)
from xllm.utils import get_init_fn
from xllm.distributed.utils import divide_and_check_no_remainder
from xllm.modules.model_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    gather_copy_model_parallel_region,
)
from xllm.modules.context_parallel import (
    gather_copy_context_parallel_region
)
from xllm.modules.fused_ops import (
    flash_attention,
    swift_efficient_attention,
    memory_efficient_dropout,
)
from xllm.modules.rotary_positional_embedding import apply_rotary_embeddings

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:
    create_block_mask = None
    flex_attention = None

_compiled_flex_attention = None


def _run_flex_attention(*args, **kwargs):
    if flex_attention is None:
        raise NotImplementedError(
            "FlexAttention block_mask path requires torch.nn.attention.flex_attention.flex_attention."
        )
    if os.environ.get("XLLM_DISABLE_COMPILED_FLEX_ATTENTION") == "1":
        return flex_attention(*args, **kwargs)

    global _compiled_flex_attention
    if _compiled_flex_attention is None:
        # Length-bucketed batches produce a handful of distinct forward shapes,
        # but the default cache limits are small enough that exhausting them
        # silently downgrades FlexAttention to the eager (unfused) path, which
        # materialises the full score matrix. Raise the limits so hitting them
        # stays visible as recompiles rather than a slow, quiet regression.
        torch._dynamo.config.cache_size_limit = max(
            getattr(torch._dynamo.config, "cache_size_limit", 8), 256
        )
        torch._dynamo.config.accumulated_recompile_limit = max(
            getattr(torch._dynamo.config, "accumulated_recompile_limit", 8), 4096
        )
        _compiled_flex_attention = torch.compile(flex_attention)
    return _compiled_flex_attention(*args, **kwargs)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    bsz, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    x = x[:, :, :, None, :].expand(bsz, slen, n_kv_heads, n_rep, head_dim)
    x = x.reshape(bsz, slen, n_kv_heads * n_rep, head_dim)
    return x


def _is_flex_block_mask(mask: Optional[Any]) -> bool:
    return (
        mask is not None
        and mask.__class__.__name__ == "BlockMask"
        and hasattr(mask, "kv_num_blocks")
        and hasattr(mask, "kv_indices")
    )


@dataclass(frozen=True)
class HybridFlashFlexMask:
    noisy_block_mask: Any
    split_len: int
    use_compiled_flex: bool = False
    row_lengths: Optional[Tuple[int, ...]] = None


MASKED_CACHE_ATTN_IMPLS = ("sdpa", "eager")
# Mask widths are rounded up to this many slots so the boolean mask handed to
# SDPA already has an aligned last dimension and torch never pads/slices it.
MASKED_CACHE_KV_ALIGN = 16


@dataclass
class PreallocatedKVCache:
    """One layer's KV cache in a fixed-capacity buffer, read through an explicit mask.

    Used instead of the ``(k, v, count)`` tuple when the caller manages cache
    validity itself (e.g. speculative / block-diffusion decoding). A forward of
    ``slen`` tokens writes its K/V into slots ``[count, count + slen)`` and every
    query attends the first ``attn_mask.shape[-1]`` slots under the caller's
    boolean mask ``[B, 1, slen, kv_len]`` (True = attend). Nothing is ever
    discarded here: a slot whose token was rejected simply stays masked, and the
    caller may move ``count`` backwards to overwrite slots that it will never mark
    valid. Buffers are allocated lazily on the first forward, in the K/V dtype.

    ``impl`` selects the attention kernel: ``"sdpa"`` runs
    ``F.scaled_dot_product_attention`` in the activation dtype with K/V expanded
    to the query heads; ``"eager"`` is a chunked fp32-softmax reference.
    """

    capacity: int
    impl: str = "sdpa"
    k: Optional[Tensor] = None
    v: Optional[Tensor] = None
    count: int = 0

    def __post_init__(self):
        if self.impl not in MASKED_CACHE_ATTN_IMPLS:
            raise ValueError(f"Unknown masked cache attention impl {self.impl!r}")
        if self.capacity <= 0 or self.capacity % MASKED_CACHE_KV_ALIGN:
            raise ValueError(
                f"capacity must be a positive multiple of {MASKED_CACHE_KV_ALIGN}, got {self.capacity}"
            )

    def select_rows(self, index: Tensor) -> "PreallocatedKVCache":
        """Keep only batch rows ``index``, e.g. to drop finished sequences.

        Rows are moved to the front of the existing buffers in place and the
        result views the first ``len(index)`` rows, so no second buffer is
        allocated: the only transient is one gather of the kept rows of this
        layer's K (then V). The storage of dropped rows is not returned to the
        allocator; the buffer keeps the size it was allocated with. Callers must
        not use ``self`` afterwards.
        """
        if self.k is None:
            return self
        n = index.numel()
        for buf in (self.k, self.v):
            buf[:n] = buf.index_select(0, index)
        return replace(self, k=self.k[:n], v=self.v[:n])

    def gather_slots(self, order: Tensor, count: int) -> "PreallocatedKVCache":
        """Per row, move slots ``order[b, :count]`` to the front of the buffer."""
        if self.k is None:
            return replace(self, count=count)
        bsz = order.shape[0]
        idx = order[:, :count, None, None].expand(bsz, count, self.k.shape[2], self.k.shape[3])
        self.k[:, :count] = torch.gather(self.k, 1, idx)
        self.v[:, :count] = torch.gather(self.v, 1, idx)
        return replace(self, count=count)


def _masked_cache_attention_sdpa(xq, k, v, mask, scale, n_rep):
    # B x H x L x D. K/V are expanded to the query heads (not enable_gqa) so the
    # memory-efficient kernel, which takes an arbitrary boolean mask, stays eligible.
    out = F.scaled_dot_product_attention(
        xq.transpose(1, 2),
        repeat_kv(k, n_rep).transpose(1, 2),
        repeat_kv(v, n_rep).transpose(1, 2),
        attn_mask=mask,
        dropout_p=0.0,
        scale=scale,
    )
    return out.transpose(1, 2)


def _masked_cache_attention_eager(xq, k, v, mask, scale, n_rep, query_chunk=256):
    # Explicit grouped-query attention with an fp32 softmax. Queries are chunked
    # to bound the fp32 score tensor on long prefills.
    bsz, slen, _, head_dim = xq.shape
    n_kv_heads, kv_len = k.shape[2], k.shape[1]
    k = k.permute(0, 2, 1, 3)  # B x G x K x D
    v = v.permute(0, 2, 1, 3)
    outs = []
    for q0 in range(0, slen, query_chunk):
        q1 = min(slen, q0 + query_chunk)
        ql = q1 - q0
        q = xq[:, q0:q1].reshape(bsz, ql, n_kv_heads, n_rep, head_dim).permute(0, 2, 3, 1, 4)
        scores = torch.matmul(
            q.reshape(bsz, n_kv_heads, n_rep * ql, head_dim), k.transpose(-1, -2)
        ).view(bsz, n_kv_heads, n_rep, ql, kv_len).float() * scale
        scores = scores.masked_fill(~mask[:, :, q0:q1].reshape(bsz, 1, 1, ql, kv_len), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v.dtype).view(bsz, n_kv_heads, n_rep * ql, kv_len)
        o = torch.matmul(probs, v).view(bsz, n_kv_heads, n_rep, ql, head_dim)
        outs.append(o.permute(0, 3, 1, 2, 4).reshape(bsz, ql, n_kv_heads * n_rep, head_dim))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def _block_mask_seq_lengths(mask: Any) -> Optional[Tuple[int, int]]:
    seq_lengths = getattr(mask, "seq_lengths", None)
    if seq_lengths is None:
        return None
    try:
        return int(seq_lengths[0]), int(seq_lengths[1])
    except (TypeError, ValueError, IndexError):
        return None


def _block_mask_q_block_size(mask: Any) -> int:
    block_size = getattr(mask, "BLOCK_SIZE", 128)
    if isinstance(block_size, tuple):
        return int(block_size[0])
    return int(block_size)


def _offset_mask_mod(mask_mod: Any, q_start: int):
    def local_mask_mod(b, h, q_idx, kv_idx):
        return mask_mod(b, h, q_idx + q_start, kv_idx)

    return local_mask_mod


def _localize_flex_block_mask(
    block_mask: Any,
    q_start: int,
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> Any:
    seq_lengths = _block_mask_seq_lengths(block_mask)
    if seq_lengths == (q_len, kv_len) or (q_start == 0 and seq_lengths is None):
        return block_mask

    mask_mod = getattr(block_mask, "mask_mod", None)
    if mask_mod is None:
        raise NotImplementedError(
            "FlexAttention block_mask path under context parallel requires a mask_mod to localize query rows."
        )

    local_mask_mod = _offset_mask_mod(mask_mod, q_start)
    q_block_size = _block_mask_q_block_size(block_mask)
    q_end = q_start + q_len

    from_kv_blocks = getattr(block_mask.__class__, "from_kv_blocks", None)
    if from_kv_blocks is not None and q_start % q_block_size == 0:
        kv_num_blocks = getattr(block_mask, "kv_num_blocks", None)
        kv_indices = getattr(block_mask, "kv_indices", None)
        if kv_num_blocks is not None and kv_indices is not None:
            q_block_start = q_start // q_block_size
            q_block_end = (q_end + q_block_size - 1) // q_block_size
            if q_block_end <= kv_num_blocks.shape[-1]:
                kwargs = {
                    "BLOCK_SIZE": getattr(block_mask, "BLOCK_SIZE", 128),
                    "mask_mod": local_mask_mod,
                    "seq_lengths": (q_len, kv_len),
                    "compute_q_blocks": getattr(block_mask, "q_indices", None) is not None,
                }
                full_kv_num_blocks = getattr(block_mask, "full_kv_num_blocks", None)
                full_kv_indices = getattr(block_mask, "full_kv_indices", None)
                if full_kv_num_blocks is not None and full_kv_indices is not None:
                    kwargs["full_kv_num_blocks"] = full_kv_num_blocks[..., q_block_start:q_block_end]
                    kwargs["full_kv_indices"] = full_kv_indices[..., q_block_start:q_block_end, :]
                try:
                    return from_kv_blocks(
                        kv_num_blocks[..., q_block_start:q_block_end],
                        kv_indices[..., q_block_start:q_block_end, :],
                        **kwargs,
                    )
                except TypeError:
                    pass

    if create_block_mask is None:
        raise NotImplementedError(
            "FlexAttention block_mask path requires torch.nn.attention.flex_attention.create_block_mask "
            "to localize a full-sequence BlockMask to the context-parallel query shard."
        )

    kv_num_blocks = getattr(block_mask, "kv_num_blocks", None)
    if kv_num_blocks is None:
        raise NotImplementedError("Cannot infer batch/head dimensions from FlexAttention BlockMask.")
    batch_size = int(kv_num_blocks.shape[0])
    num_heads = None if int(kv_num_blocks.shape[1]) == 1 else int(kv_num_blocks.shape[1])
    return create_block_mask(
        local_mask_mod,
        B=batch_size,
        H=num_heads,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        device=device,
    )


class _InnerAttention(nn.Module):
    """
    Inner attention that is checkpointed if selective activation checkpointing
    """

    def __init__(
        self,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_head_dim: int,
        dropout: float,
        efficient_attn: Optional[str],
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.dropout = dropout
        self.efficient_attn = efficient_attn
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(
        self,
        xq: Tensor,
        xk: Tensor,
        xv: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor],
        segments: Optional[Any],
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor, int]] = None,
        discard_kv_length: int = 0,
        block_mask: Optional[Any] = None,
    ):
        hybrid_mask = block_mask if isinstance(block_mask, HybridFlashFlexMask) else None
        if _is_flex_block_mask(attn_mask):
            if block_mask is not None:
                raise ValueError("Pass FlexAttention BlockMask through either attn_mask or block_mask, not both.")
            block_mask = attn_mask
            attn_mask = None
        elif block_mask is not None and hybrid_mask is None and not _is_flex_block_mask(block_mask):
            raise TypeError("block_mask must be a BlockMask or HybridFlashFlexMask")
        if hybrid_mask is not None:
            if self.efficient_attn != "flash":
                raise ValueError("Hybrid attention requires efficient_attn=flash")
            if not _is_flex_block_mask(hybrid_mask.noisy_block_mask):
                raise TypeError("Hybrid noisy mask must be a FlexAttention BlockMask")

        bs, slen, _ = xq.shape
        xq = xq.view(bs, slen, self.n_heads, self.head_dim)
        xk = xk.view(bs, slen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bs, slen, self.n_kv_heads, self.head_dim)

        if self.rope_head_dim == self.head_dim:
            xq, xk = apply_rotary_embeddings(xq, xk, freqs_cis=freqs_cis, backward=False)
        elif self.rope_head_dim > 0:
            xq_rope, xq_nope = torch.split(xq, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
            xk_rope, xk_nope = torch.split(xk, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
            xq_rope, xk_rope = apply_rotary_embeddings(xq_rope, xk_rope, freqs_cis=freqs_cis, backward=False)
            xq = torch.cat([xq_rope, xq_nope], dim=-1)
            xk = torch.cat([xk_rope, xk_nope], dim=-1)

        if isinstance(cache, PreallocatedKVCache):
            return self._masked_cache_forward(
                xq, xk, xv, attn_mask, segments, cache, discard_kv_length, block_mask)

        cp_rank = get_context_parallel_rank()
        q_start = cp_rank * slen
        if block_mask is None:
            end = (cp_rank + 1) * slen
            xk = gather_copy_context_parallel_region(xk, dim=1)[:, :end]
            xv = gather_copy_context_parallel_region(xv, dim=1)[:, :end]
        else:
            if cache is not None:
                raise NotImplementedError("FlexAttention block_mask path does not support KV cache.")
            if segments is not None:
                raise NotImplementedError("FlexAttention block_mask path does not support multi_segments.")
            if flex_attention is None:
                raise NotImplementedError(
                    "FlexAttention block_mask path requires torch.nn.attention.flex_attention.flex_attention."
                )
            if self.training and self.dropout > 0.0:
                raise NotImplementedError("FlexAttention block_mask path does not support attention dropout.")
            xk = gather_copy_context_parallel_region(xk, dim=1)
            xv = gather_copy_context_parallel_region(xv, dim=1)

        new_cache = None
        if cache is not None:
            assert segments is None
            cache_k, cache_v, count = cache
            if cache_k is not None and discard_kv_length != count:
                if discard_kv_length == 0:
                    xk = torch.cat([cache_k, xk], dim=1)
                    xv = torch.cat([cache_v, xv], dim=1)
                else:
                    xk = torch.cat([cache_k[:, :-discard_kv_length], xk], dim=1)
                    xv = torch.cat([cache_v[:, :-discard_kv_length], xv], dim=1)

            count += (slen - discard_kv_length)
            cache_k = xk.detach()
            cache_v = xv.detach()
            new_cache = (cache_k, cache_v, count)

        if hybrid_mask is not None:
            split_len = int(hybrid_mask.split_len)
            lengths = hybrid_mask.row_lengths
            if split_len <= 0 or (lengths is None and slen != 2 * split_len):
                raise ValueError("Invalid hybrid split length")
            n_rep = self.n_heads // self.n_kv_heads
            flex_k = repeat_kv(xk, n_rep).transpose(1, 2).contiguous()
            flex_v = repeat_kv(xv, n_rep).transpose(1, 2).contiguous()
            noisy_q = xq[:, :split_len].transpose(1, 2).contiguous()
            flex_fn = _run_flex_attention if hybrid_mask.use_compiled_flex else flex_attention
            noisy_output = flex_fn(
                noisy_q, flex_k, flex_v,
                block_mask=hybrid_mask.noisy_block_mask, scale=self.scale,
            ).transpose(1, 2).contiguous()
            if lengths is None:
                clean_output = flash_attention(
                    xq[:, split_len:], xk[:, split_len:], xv[:, split_len:],
                    None, None, None, None, self.scale, self.dropout, True, deterministic,
                )
                output = torch.cat((noisy_output, clean_output), dim=1)
            else:
                if len(lengths) != bs or any(n <= 0 or n > split_len or 2 * n > slen for n in lengths):
                    raise ValueError("Invalid hybrid row lengths")
                rows = []
                for row, n in enumerate(lengths):
                    clean_output = flash_attention(
                        xq[row:row + 1, n:2 * n],
                        xk[row:row + 1, n:2 * n],
                        xv[row:row + 1, n:2 * n],
                        None, None, None, None, self.scale, self.dropout, True, deterministic,
                    )
                    padding_output = repeat_kv(xv[row:row + 1, 2 * n:], n_rep)
                    rows.append(torch.cat(
                        (noisy_output[row:row + 1, :n], clean_output, padding_output), dim=1
                    ))
                output = torch.cat(rows, dim=0)
        elif block_mask is not None:
            n_rep = self.n_heads // self.n_kv_heads
            xk = repeat_kv(xk, n_rep)
            xv = repeat_kv(xv, n_rep)
            local_block_mask = _localize_flex_block_mask(
                block_mask,
                q_start=q_start,
                q_len=slen,
                kv_len=xk.shape[1],
                device=xq.device,
            )
            # flex_attention expects B x H x L x D.
            xq = xq.transpose(1, 2).contiguous()
            xk = xk.transpose(1, 2).contiguous()
            xv = xv.transpose(1, 2).contiguous()
            output = _run_flex_attention(xq, xk, xv, block_mask=local_block_mask, scale=self.scale)
            output = output.transpose(1, 2).contiguous()
        elif self.efficient_attn is None:
            n_rep = self.n_heads // self.n_kv_heads
            xk = repeat_kv(xk, n_rep)
            xv = repeat_kv(xv, n_rep)
            # B x H x L x D
            xq = xq.transpose(1, 2)
            xk = xk.transpose(1, 2)
            xv = xv.transpose(1, 2)
            assert attn_mask is not None
            if segments is not None:
                attn_mask = attn_mask.masked_fill(segments, value=float("-inf"))
            # B x H x L x L
            scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
            scores = scores + attn_mask.unsqueeze(1)
            scores = F.softmax(scores, dim=-1, dtype=torch.float32).to(xq)
            scores = memory_efficient_dropout(scores, self.dropout, self.training)
            # B x H x L x S -> B x L x H x S
            output = torch.matmul(scores, xv)
            output = output.transpose(1, 2).contiguous()
        elif self.efficient_attn == 'swift':
            n_rep = self.n_heads // self.n_kv_heads
            xk = repeat_kv(xk, n_rep)
            xv = repeat_kv(xv, n_rep)

            assert attn_mask is None
            if segments is not None:
                q_segment_idx, k_segment_idx, _, _, _ = segments
            else:
                q_segment_idx, k_segment_idx = None, None

            if slen == 1 and cache is not None:
                use_causal_mask = False
            else:
                use_causal_mask = True
            output = swift_efficient_attention(
                xq, xk, xv, q_segment_idx, k_segment_idx, self.scale, self.dropout, use_causal_mask, self.training
            )
        elif self.efficient_attn == 'flash':
            assert attn_mask is None
            if segments is not None:
                cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, total_seqlen_k = segments
                xk = xk[:, -total_seqlen_k:]
                xv = xv[:, -total_seqlen_k:]
            else:
                cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k = None, None, None, None

            output = flash_attention(
                xq, xk, xv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                self.scale, self.dropout, True, deterministic
            )
        else:
            raise ValueError(f"Unknown efficient attention: {self.efficient_attn}")

        output = output.view(bs, slen, -1)
        return output, new_cache

    def _masked_cache_forward(self, xq, xk, xv, attn_mask, segments, cache, discard_kv_length, block_mask):
        if block_mask is not None or segments is not None:
            raise NotImplementedError("PreallocatedKVCache supports neither block_mask nor segments.")
        if discard_kv_length:
            raise ValueError("PreallocatedKVCache is addressed by mask; move count instead of discarding.")
        if self.training and self.dropout > 0.0:
            raise NotImplementedError("PreallocatedKVCache does not support attention dropout.")
        bs, slen = xq.shape[:2]
        end = cache.count + slen
        if not (torch.is_tensor(attn_mask) and attn_mask.dtype == torch.bool and attn_mask.dim() == 4):
            raise TypeError("PreallocatedKVCache requires a boolean attn_mask [B, 1, Q, K].")
        kv_len = attn_mask.shape[-1]
        if attn_mask.shape[:3] != (bs, 1, slen) or not end <= kv_len <= cache.capacity:
            raise ValueError(
                f"attn_mask {tuple(attn_mask.shape)} does not fit count={cache.count}, "
                f"slen={slen}, capacity={cache.capacity}"
            )
        k_buf, v_buf = cache.k, cache.v
        if k_buf is None:
            k_buf = xk.new_zeros(bs, cache.capacity, self.n_kv_heads, self.head_dim)
            v_buf = xv.new_zeros(bs, cache.capacity, self.n_kv_heads, self.head_dim)
        k_buf[:, cache.count:end] = xk
        v_buf[:, cache.count:end] = xv
        n_rep = self.n_heads // self.n_kv_heads
        attend = _masked_cache_attention_sdpa if cache.impl == "sdpa" else _masked_cache_attention_eager
        output = attend(xq, k_buf[:, :kv_len], v_buf[:, :kv_len], attn_mask.contiguous(), self.scale, n_rep)
        return output.reshape(bs, slen, -1), replace(cache, k=k_buf, v=v_buf, count=end)

    def extra_repr(self) -> str:
        return 'heads={}, kv_heads={}, head_dim={}, rope_head_dim={}'.format(
            self.n_heads, self.n_kv_heads, self.head_dim, self.rope_head_dim
        )


class MultiheadAttention(nn.Module):
    """Multi-headed attention.

    See "Attention Is All You Need" for more details.
    """

    def __init__(
        self,
        mdim: int,
        n_heads: int,
        n_kv_heads: Optional[int],
        head_dim: Optional[int],
        rope_head_dim: Optional[int],
        qknorm: bool,
        norm_eps: float,
        apply_attn_gate: bool,
        attn_gate_func: Optional[str],
        attention_dropout: float,
        hidden_dropout: float,
        efficient_attn: Optional[str],
        init_mode: str = 'he',
        init_std: Optional[float] = None,
        qknorm_memory_efficient: bool = True,
    ):
        super().__init__()
        self.mdim = mdim
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.head_dim = mdim // n_heads if head_dim is None else head_dim
        self.rope_head_dim = self.head_dim if rope_head_dim is None else rope_head_dim
        assert self.n_heads % self.n_kv_heads == 0
        assert 0 <= self.rope_head_dim <= self.head_dim
        self.qknorm = qknorm

        # Divide the weight matrix along the last dimension.
        model_parallel_world_size = get_model_parallel_world_size()
        self.local_heads = divide_and_check_no_remainder(self.n_heads, model_parallel_world_size)
        self.local_kv_heads = divide_and_check_no_remainder(self.n_kv_heads, model_parallel_world_size)

        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        self.efficient_attn = efficient_attn
        self.apply_attn_gate = apply_attn_gate
        self.attn_gate_fn = attn_gate_func
        self.init_mode = init_mode
        self.init_std = init_std

        init_fn = get_init_fn(init_mode, dim=mdim, std=init_std)
        self.wq = ColumnParallelLinear(
            mdim,
            self.n_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        self.wk = ColumnParallelLinear(
            mdim,
            self.n_kv_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        self.wv = ColumnParallelLinear(
            mdim,
            self.n_kv_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

        self.wr = ColumnParallelLinear(
            mdim,
            self.n_heads * self.head_dim,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        ) if self.apply_attn_gate else None

        self.query_norm = GroupRMSNorm(
            self.n_heads * self.head_dim,
            num_groups=self.n_heads,
            elementwise_affine=True,
            eps=norm_eps,
            # memory_efficient saves y and divides by the gain in backward, which is
            # inf/NaN for gains at (or near) zero; qknorm_memory_efficient=False saves x.
            memory_efficient=qknorm_memory_efficient,
        ) if self.qknorm else None

        self.key_norm = GroupRMSNorm(
            self.n_kv_heads * self.head_dim,
            num_groups=self.n_kv_heads,
            elementwise_affine=True,
            eps=norm_eps,
            memory_efficient=qknorm_memory_efficient,
        ) if self.qknorm else None

        self.inner_attention = _InnerAttention(
            self.local_heads,
            self.local_kv_heads,
            self.head_dim,
            self.rope_head_dim,
            self.attention_dropout,
            self.efficient_attn,
        )

        self.wo = RowParallelLinear(
            self.n_heads * self.head_dim,
            mdim,
            bias=False,
            input_is_parallel=True,
            parallel_output=True,
            init_method=init_fn,
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor]] = None,
        discard_kv_length: int = 0,
        block_mask: Optional[Any] = None,
    ):
        # gather when grouped norm layer
        mx = gather_copy_model_parallel_region(x) if x.shape[-1] < self.mdim else x
        xq = self.wq(mx)
        xk = self.wk(mx)
        xv = self.wv(mx)
        if self.qknorm:
            xq = self.query_norm(xq)
            xk = self.key_norm(xk)

        attn, new_cache = self.inner_attention(
            xq, xk, xv, freqs_cis, attn_mask, segments, deterministic,
            cache, discard_kv_length=discard_kv_length, block_mask=block_mask)
        if self.apply_attn_gate:
            if self.attn_gate_fn == "silu":
                r = F.silu(self.wr(mx))
            elif self.attn_gate_fn == "softplus":
                r = F.softplus(self.wr(mx), beta=math.log(2))
            else:
                raise ValueError(f"Unknown attention gate function {self.attn_gate_fn}")
            attn = attn * r

        attn = memory_efficient_dropout(attn, self.hidden_dropout, self.training)
        out = self.wo(attn)

        return out, new_cache

    def extra_repr(self) -> str:
        return 'dim={}, heads={} ({}), head_dim={} ({}), eff_attn={}, gate={}, init={} ({})'.format(
            self.mdim, self.n_heads, self.n_kv_heads, self.head_dim, self.rope_head_dim,
            self.efficient_attn, self.attn_gate_fn if self.apply_attn_gate else None,
            self.init_mode, self.init_std
        )
