from typing import Optional, Tuple, List, Any
from contextlib import contextmanager
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.distributed.fsdp.wrap import wrap

from xllm.configuration import ConfStore
from xllm.data.tokenizer import Tokenizer
from xllm.modules import (
    MultiheadAttention,
    NormalizedFeedForwardNetwork,
    MOVAttention,
    NormalizedMoE,
    RotaryEmbedding,
    GroupLayerNorm,
    GroupRMSNorm,
)
from xllm.modules.fused_ops import memory_efficient_dropout
from xllm.modules.multihead_attention import HybridFlashFlexMask, PreallocatedKVCache
from xllm.modules.moe.router import get_router_kl_context, use_router_kl_context
from xllm.modules.model_parallel import (
    ParallelEmbedding,
    ColumnParallelLinear,
    vocab_parallel_cross_entropy,
    gather_copy_model_parallel_region,
)
from xllm.modules.context_parallel import gather_from_context_parallel_region
from xllm.config import ModelConf, parse_layer_id_ranges
from xllm.lora import (
    derive_lora_dropout_seed,
    lora_enabled,
    lora_runtime,
    synchronize_lora_dropout_seed,
)
# Default to the A-column/B-row implementation. The sharded trainers install it
# on this module before build_model, so it is the layout every LoRA checkpoint
# in this repo is written with. The eval/reload path (xllm.reloading ->
# build_model) rebuilds the model in a fresh process where that monkey-patch is
# absent, and xllm.lora.apply_lora cannot even be called with
# lora_sparse_mask_compute, nor load the sharded parameter shapes.
from xllm.lora_sharded import apply_lora, mark_tp_grad_sum
from xllm.parameter_layout import mark_tensor_parallel_replicated
from xllm.models.xllm import XLLModel
from xllm.distributed import (
    get_context_parallel_world_size,
    get_context_parallel_rank,
    get_model_parallel_world_size,
    get_model_parallel_rank,
)
from xllm.models.fused_blocks import (
    TransformerBlockFunction,
    TransformerMoEBlockFunction,
    TransformerMoVABlockFunction,
    TransformerOutputLayerFunction,
)
from xllm.utils import (
    get_init_fn,
    abs_stats_,
)


def _is_flex_block_mask(mask: Optional[Any]) -> bool:
    return (
        mask is not None
        and mask.__class__.__name__ == "BlockMask"
        and hasattr(mask, "kv_num_blocks")
        and hasattr(mask, "kv_indices")
    )


def _freeze_skipped_lora_layer(layer: nn.Module, train_bias: str) -> None:
    layer.requires_grad_(False)
    if train_bias == "all":
        for name, param in layer.named_parameters():
            if name.endswith(".bias"):
                param.requires_grad = True


class TransformerBlock(nn.Module):

    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.two_hop_residual = cfg.two_hop_residual
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_attention = cfg.recompute_attention
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.dropout = cfg.dropout
        self.apply_rmsnorm = cfg.apply_rmsnorm

        if self.fused_block:
            assert cfg.efficient_attn == 'flash', "Flash attention is required for fused block."

        norm_cls = GroupRMSNorm if cfg.apply_rmsnorm else GroupLayerNorm
        self.norm = norm_cls(
            cfg.model_dim,
            num_groups=cfg.layernorm_num_groups,
            elementwise_affine=cfg.norm_affine,
            eps=cfg.norm_eps,
            memory_efficient=cfg.memory_efficient_norm
        )

        self.attention = MultiheadAttention(
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.rope_head_dim,
            qknorm=cfg.qknorm,
            qknorm_memory_efficient=cfg.qknorm_memory_efficient,
            norm_eps=cfg.norm_eps,
            apply_attn_gate=cfg.apply_attn_gate,
            attn_gate_func=cfg.attn_gate_func,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
            efficient_attn=cfg.efficient_attn,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

        rescale = 0.1 * (0.5 ** layer_id) if cfg.rescale_nffn else None
        self.nffn = NormalizedFeedForwardNetwork(
            model_dim=cfg.model_dim,
            ffn_hidden_dim=cfg.ffn_hidden_dim,
            swiglu=cfg.swiglu,
            dropout=cfg.dropout,
            hidden_dropout=cfg.hidden_dropout,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            norm_eps=cfg.norm_eps,
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            rescale=rescale,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
            ffn_chunk_size=cfg.ffn_chunk_size,
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor, int]] = None,
        discard_kv_length: int = 0,
        block_mask: Optional[Any] = None,
        lora_mask: Optional[Tensor] = None,
    ):
        if self.fused_block and self.training and block_mask is None:
            fn = TransformerBlockFunction
            return fn.apply(
                x,
                freqs_cis,
                segments,
                self.norm.weight,
                self.norm.bias,
                self.attention.wq.weight,
                self.attention.wk.weight,
                self.attention.wv.weight,
                self.attention.wr.weight if self.attention.apply_attn_gate else None,
                self.attention.wo.weight,
                self.attention.query_norm.weight if self.attention.qknorm else None,
                self.attention.key_norm.weight if self.attention.qknorm else None,
                self.attention.local_heads,
                self.attention.local_kv_heads,
                self.attention.head_dim,
                self.attention.rope_head_dim,
                self.nffn.norm.weight,
                self.nffn.norm.bias,
                self.nffn.norm.groups_per_partition,
                self.nffn.fc1.weight,
                self.nffn.fc2.weight,
                self.nffn.fc3.weight if self.nffn.swiglu else None,
                self.norm.eps,
                self.attention.attn_gate_fn,
                self.dropout,
                self.attention.attention_dropout,
                self.attention.hidden_dropout,
                self.nffn.swiglu,
                self.two_hop_residual,
                self.apply_rmsnorm,
                self.norm.gather_input,
                self.attention.efficient_attn,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_attention,
                self.recompute_fc1_out,
                self.recompute_fc3_out
            )

        y, cache = self.attention(
            self.norm(x), freqs_cis, attn_mask, segments, deterministic,
            cache, discard_kv_length=discard_kv_length, block_mask=block_mask)
        # residual
        y = memory_efficient_dropout(y, self.dropout, self.training) + x
        # FFN
        out = self.nffn(y, x if self.two_hop_residual else y)

        return out, None, cache


class TransformerMoEBlock(nn.Module):

    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.two_hop_residual = cfg.two_hop_residual
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_attention = cfg.recompute_attention
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.recompute_router = cfg.recompute_router
        self.dropout = cfg.dropout
        self.apply_rmsnorm = cfg.apply_rmsnorm

        if self.fused_block:
            assert cfg.efficient_attn == 'flash', "Flash attention is required for fused block."

        norm_cls = GroupRMSNorm if cfg.apply_rmsnorm else GroupLayerNorm
        self.norm = norm_cls(
            cfg.model_dim,
            num_groups=cfg.layernorm_num_groups,
            elementwise_affine=cfg.norm_affine,
            eps=cfg.norm_eps,
            memory_efficient=cfg.memory_efficient_norm
        )

        self.attention = MultiheadAttention(
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.rope_head_dim,
            qknorm=cfg.qknorm,
            qknorm_memory_efficient=cfg.qknorm_memory_efficient,
            norm_eps=cfg.norm_eps,
            apply_attn_gate=cfg.apply_attn_gate,
            attn_gate_func=cfg.attn_gate_func,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
            efficient_attn=cfg.efficient_attn,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

        self.moe = NormalizedMoE(
            model_dim=cfg.model_dim,
            expert_inter_dim=cfg.expert_inter_dim,
            num_experts=cfg.num_experts,
            num_activated_experts=cfg.num_activated_experts,
            num_shared_experts=cfg.num_shared_experts,
            expert_backend=cfg.moe_expert_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            dropout=cfg.dropout,
            hidden_dropout=cfg.hidden_dropout,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            norm_eps=cfg.norm_eps,
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor, int]] = None,
        discard_kv_length: int = 0,
        block_mask: Optional[Any] = None,
        lora_mask: Optional[Tensor] = None,
    ):
        if self.fused_block and self.training and block_mask is None:
            fn = TransformerMoEBlockFunction
            return fn.apply(
                x,
                freqs_cis,
                segments,
                self.norm.weight,
                self.norm.bias,
                self.attention.wq.weight,
                self.attention.wk.weight,
                self.attention.wv.weight,
                self.attention.wr.weight if self.attention.apply_attn_gate else None,
                self.attention.wo.weight,
                self.attention.query_norm.weight if self.attention.qknorm else None,
                self.attention.key_norm.weight if self.attention.qknorm else None,
                self.attention.local_heads,
                self.attention.local_kv_heads,
                self.attention.head_dim,
                self.attention.rope_head_dim,
                self.moe.norm.weight,
                self.moe.norm.bias,
                self.moe.norm.groups_per_partition,
                self.moe.fc1.weight if self.moe.fc1 is not None else None,
                self.moe.fc2.weight if self.moe.fc2 is not None else None,
                self.moe.fc3.weight if self.moe.fc3 is not None else None,
                self.moe.router.weight,
                self.moe.n_experts,
                self.moe.n_local_experts,
                self.moe.expert_start_idx,
                self.moe.expert_end_idx,
                self.moe.topk,
                self.moe.router.score_func,
                self.moe.router.bias,
                self.moe.router.bias_update_rate,
                self.moe.router.scaling_factor,
                moe_router_load_balancing_type,
                self.moe.experts.weight1,
                self.moe.experts.weight2,
                self.moe.experts.weight3,
                self.moe.experts.backend,
                self.norm.eps,
                self.attention.attn_gate_fn,
                self.dropout,
                self.attention.attention_dropout,
                self.attention.hidden_dropout,
                self.two_hop_residual,
                self.apply_rmsnorm,
                self.norm.gather_input,
                self.attention.efficient_attn,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_attention,
                self.recompute_fc1_out,
                self.recompute_fc3_out,
                self.recompute_router,
            )

        y, cache = self.attention(
            self.norm(x), freqs_cis, attn_mask, segments, deterministic,
            cache, discard_kv_length=discard_kv_length, block_mask=block_mask
        )
        # residual
        y = memory_efficient_dropout(y, self.dropout, self.training) + x
        # MoE
        out, aux_loss = self.moe(y, x if self.two_hop_residual else y, moe_router_load_balancing_type)

        return out, aux_loss, cache


class TransformerMoVABlock(nn.Module):

    def __init__(self, cfg: ModelConf, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.two_hop_residual = cfg.two_hop_residual
        self.fused_block = cfg.fused_block
        self.recompute_q = cfg.recompute_q
        self.recompute_kv = cfg.recompute_v
        self.recompute_attention = cfg.recompute_attention
        self.recompute_fc1_out = cfg.recompute_fc1_out
        self.recompute_fc3_out = cfg.recompute_fc3_out
        self.recompute_router = cfg.recompute_router
        self.dropout = cfg.dropout
        self.apply_rmsnorm = cfg.apply_rmsnorm

        if self.fused_block:
            assert cfg.efficient_attn == 'flash', "Flash attention is required for fused block."

        norm_cls = GroupRMSNorm if cfg.apply_rmsnorm else GroupLayerNorm
        self.norm = norm_cls(
            cfg.model_dim,
            num_groups=cfg.layernorm_num_groups,
            elementwise_affine=cfg.norm_affine,
            eps=cfg.norm_eps,
            memory_efficient=cfg.memory_efficient_norm
        )

        self.mova = MOVAttention(
            mdim=cfg.model_dim,
            n_heads=cfg.num_heads,
            n_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.rope_head_dim,
            num_values=cfg.num_values,
            num_activated_values=cfg.num_activated_values,
            qknorm=cfg.qknorm,
            norm_eps=cfg.norm_eps,
            apply_attn_gate=cfg.apply_attn_gate,
            attn_gate_func=cfg.attn_gate_func,
            attention_dropout=cfg.attention_dropout,
            hidden_dropout=cfg.hidden_dropout,
            efficient_attn=cfg.efficient_attn,
            value_backend=cfg.mova_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std,
        )

        self.moe = NormalizedMoE(
            model_dim=cfg.model_dim,
            expert_inter_dim=cfg.expert_inter_dim,
            num_experts=cfg.num_experts,
            num_activated_experts=cfg.num_activated_experts,
            num_shared_experts=cfg.num_shared_experts,
            expert_backend=cfg.moe_expert_backend,
            router_score_func=cfg.moe_router_score_func,
            router_bias=cfg.moe_router_bias,
            router_bias_update_rate=cfg.moe_router_bias_update_rate,
            router_scaling_factor=cfg.moe_router_scaling_factor,
            dropout=cfg.dropout,
            hidden_dropout=cfg.hidden_dropout,
            norm_num_groups=cfg.layernorm_num_groups,
            norm_affine=cfg.norm_affine,
            norm_eps=cfg.norm_eps,
            memory_efficient_norm=cfg.memory_efficient_norm,
            apply_rmsnorm=cfg.apply_rmsnorm,
            init_mode=cfg.init_mode,
            init_std=cfg.init_std
        )

    def forward(
        self,
        x: Tensor,
        freqs_cis: Optional[Tensor],
        attn_mask: Optional[Tensor] = None,
        segments: Optional[Any] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        deterministic: bool = True,
        cache: Optional[Tuple[Tensor, Tensor, int]] = None,
        discard_kv_length: int = 0,
        block_mask: Optional[Any] = None,
        lora_mask: Optional[Tensor] = None,
    ):
        if block_mask is not None and self.fused_block and self.training:
            raise NotImplementedError("MoVA BlockMask requires fused_block=false")

        if self.fused_block and self.training:
            fn = TransformerMoVABlockFunction
            return fn.apply(
                x,
                freqs_cis,
                segments,
                self.norm.weight,
                self.norm.bias,
                self.mova.wq.weight,
                self.mova.wk.weight,
                self.mova.wv.weight,
                self.mova.wr.weight if self.mova.apply_attn_gate else None,
                self.mova.wo.weight,
                self.mova.query_norm.weight if self.mova.qknorm else None,
                self.mova.key_norm.weight if self.mova.qknorm else None,
                self.mova.local_heads,
                self.mova.local_kv_heads,
                self.mova.head_dim,
                self.mova.rope_head_dim,
                self.mova.router.weight,
                self.mova.n_values,
                self.mova.topk,
                self.mova.router.bias,
                self.mova.value_backend,
                self.moe.norm.weight,
                self.moe.norm.bias,
                self.moe.norm.groups_per_partition,
                self.moe.fc1.weight if self.moe.fc1 is not None else None,
                self.moe.fc2.weight if self.moe.fc2 is not None else None,
                self.moe.fc3.weight if self.moe.fc3 is not None else None,
                self.moe.router.weight,
                self.moe.n_experts,
                self.moe.n_local_experts,
                self.moe.expert_start_idx,
                self.moe.expert_end_idx,
                self.moe.topk,
                self.moe.router.score_func,
                self.moe.router.bias,
                self.moe.router.bias_update_rate,
                self.moe.router.scaling_factor,
                moe_router_load_balancing_type,
                self.moe.experts.weight1,
                self.moe.experts.weight2,
                self.moe.experts.weight3,
                self.moe.experts.backend,
                self.norm.eps,
                self.mova.attn_gate_fn,
                self.dropout,
                self.mova.attention_dropout,
                self.mova.hidden_dropout,
                self.two_hop_residual,
                self.apply_rmsnorm,
                self.norm.gather_input,
                self.mova.efficient_attn,
                deterministic,
                self.recompute_q,
                self.recompute_kv,
                self.recompute_attention,
                self.recompute_fc1_out,
                self.recompute_fc3_out,
                self.recompute_router,
            )

        y, aux_loss_mova, cache = self.mova(
            self.norm(x), freqs_cis, attn_mask, segments, deterministic, cache,
            moe_router_load_balancing_type, block_mask=block_mask, lora_mask=lora_mask,
            discard_kv_length=discard_kv_length,
        )
        # residual
        y = memory_efficient_dropout(y, self.dropout, self.training) + x
        # MoE
        out, aux_loss_moe = self.moe(y, x if self.two_hop_residual else y, moe_router_load_balancing_type)
        aux_loss = None if aux_loss_mova is None else (aux_loss_mova + aux_loss_moe) * 0.5

        return out, aux_loss, cache


class TransformerOutputLayer(nn.Module):
    def __init__(self, cfg: ModelConf):
        super().__init__()

        self.model_dim = cfg.model_dim
        self.output_size = cfg.vocab_size if cfg.output_size == -1 else cfg.output_size
        self.apply_rmsnorm = cfg.apply_rmsnorm
        # self.fused_block = cfg.fused_block
        self.fused_block = False  # Hack to retrun logits
        self.recompute_logits = cfg.recompute_logits

        norm_cls = GroupRMSNorm if cfg.apply_rmsnorm else GroupLayerNorm
        self.final_norm = norm_cls(
            cfg.model_dim,
            num_groups=cfg.layernorm_num_groups,
            elementwise_affine=cfg.norm_affine,
            eps=cfg.norm_eps,
            memory_efficient=cfg.memory_efficient_norm
        )

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_logits_std)
        self.output = ColumnParallelLinear(
            self.model_dim,
            self.output_size,
            bias=False,
            input_is_parallel=False,
            disable_input_reduce=True,
            gather_output=False,
            init_method=init_fn
        )

    def forward(
        self,
        x: Tensor,
        y: Optional[Tensor],
        mask: Optional[Tensor] = None,
        return_normalized_hidden: bool = False,
    ):
        if return_normalized_hidden and y is not None:
            raise ValueError("Normalized features require logits mode")
        if self.fused_block and self.training:
            if return_normalized_hidden:
                raise ValueError("Fused output layer cannot return normalized features")
            assert y is not None
            fn = TransformerOutputLayerFunction
            return fn.apply(
                x,
                y,
                mask,
                self.final_norm.weight,
                self.final_norm.bias,
                self.final_norm.groups_per_partition,
                self.output.weight,
                self.final_norm.eps,
                self.apply_rmsnorm,
                self.final_norm.gather_input,
                self.recompute_logits,
            )

        x = self.final_norm(x)
        if not self.final_norm.gather_input:
            x = gather_copy_model_parallel_region(x)
        logits = self.output(x).float()
        if return_normalized_hidden:
            return logits, x
        if y is None:
            return logits
        else:
            loss = vocab_parallel_cross_entropy(logits, y)
            if mask is not None:
                loss = loss * mask.to(loss)
            return loss


def wrap_frozen_submodules(layer: nn.Module, min_numel: int, wrap_fn=wrap) -> List[str]:
    """Wrap each maximal all-frozen child subtree of ``layer`` with ``wrap_fn``.

    FSDP1 flattens a unit's parameters in ``module.parameters()`` order and
    splits the flat parameter into equal contiguous chunks. In a frozen-base
    LoRA layer the trainable tensors are a few percent of the elements and sit
    before the routed experts, so nearly all of them land in shard 0. Giving
    each large frozen subtree its own nested FSDP unit leaves the layer's outer
    flat parameter mostly trainable, and so evenly sharded.

    A subtree is wrapped when all its parameters are frozen and it holds at
    least ``min_numel`` elements; smaller frozen subtrees (norms, routers) stay
    in the outer unit. Subtrees containing trainable parameters are descended
    into. Module and parameter names are untouched apart from FSDP's own
    ``_fsdp_wrapped_module`` component, which FQN-based state dicts strip.
    Outside an ``enable_wrap`` context ``wrap`` is the identity.

    A layer with no trainable parameters at all (e.g. one listed in
    ``lora_skip_layer_ids``) is left alone: it carries no optimizer state to
    balance, and splitting it would only add FSDP units and collectives. The
    caller wraps it as a single frozen unit, as without this option.
    """
    wrapped: List[str] = []
    if not any(param.requires_grad for param in layer.parameters()):
        return wrapped

    def visit(prefix: str, module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            params = list(child.parameters())
            if not params:
                continue
            path = f"{prefix}{name}"
            if not any(param.requires_grad for param in params):
                if sum(param.numel() for param in params) >= min_numel:
                    setattr(module, name, wrap_fn(child))
                    wrapped.append(path)
                continue
            visit(f"{path}.", child)

    visit("", layer)
    return wrapped


def should_checkpoint_transformer_layer(
    layerwise_ckpt: bool, skip_interval: int, layer_id: int, every: int = 0
) -> bool:
    if not layerwise_ckpt:
        return False
    if every > 0:
        return (layer_id + 1) % every == 0
    return skip_interval <= 0 or (layer_id + 1) % skip_interval != 0


class Transformer(XLLModel):
    def __init__(self, cfg: ModelConf, tokenizer: Tokenizer):
        super().__init__(cfg, tokenizer)
        self.chunk_size = cfg.chunk_size
        self.context_parallel_size = get_context_parallel_world_size()
        self.context_parallel_rank = get_context_parallel_rank()
        self.lora_param_count = 0
        self.lora_summary = None
        self.lora_sparse_mask_compute = cfg.lora_sparse_mask_compute
        self.layerwise_ckpt_skip_interval = cfg.layerwise_ckpt_skip_interval
        self.layerwise_ckpt_every = cfg.layerwise_ckpt_every
        use_lora = lora_enabled(cfg.lora_rank)
        lora_skip_layers = (
            set(parse_layer_id_ranges(cfg.lora_skip_layer_ids, cfg.num_layers))
            if use_lora
            else set()
        )
        lora_applied_layers = []

        init_fn = get_init_fn('gaussian', dim=self.model_dim, std=cfg.init_embed_std)
        embed = ParallelEmbedding(self.vocab_size, self.model_dim, gather_output=False, init_method=init_fn)
        if use_lora and cfg.lora_freeze_base:
            embed.requires_grad_(False)
        self.embed = wrap(embed)

        assert self.v_head_dim == self.head_dim
        if self.rope_head_dim > 0:
            self.rope = RotaryEmbedding(
                self.rope_head_dim,
                cfg.chunk_size * 16,
                base=cfg.rope_base,
                rope_type=cfg.rope_type,
                scaling_factor=cfg.rope_scaling_factor,
                original_max_position_embeddings=cfg.rope_original_max_position_embeddings,
                attention_factor=cfg.rope_attention_factor,
                beta_fast=cfg.rope_beta_fast,
                beta_slow=cfg.rope_beta_slow,
                truncate=cfg.rope_truncate,
            )
        else:
            self.rope = None
        self.qknorm = cfg.qknorm
        self.apply_attn_gate = cfg.apply_attn_gate

        self.layers = nn.ModuleList()
        lora_summaries = []
        for layer_id in range(self.num_layers):
            block_cls = TransformerBlock if layer_id < self.num_dense_layers else \
                (TransformerMoVABlock if self.num_values > 0 else TransformerMoEBlock)
            layer = block_cls(cfg, layer_id)
            if use_lora and layer_id not in lora_skip_layers:
                lora_kwargs = dict(
                    rank=cfg.lora_rank,
                    alpha=cfg.lora_alpha,
                    dropout=cfg.lora_dropout,
                    target_modules=cfg.lora_targets,
                    freeze_base=cfg.lora_freeze_base,
                    train_bias=cfg.lora_train_bias,
                )
                if cfg.lora_sparse_mask_compute:
                    lora_kwargs["sparse_mask_compute"] = True
                if cfg.lora_expert_mode != "per_expert":
                    lora_kwargs["expert_mode"] = cfg.lora_expert_mode
                if cfg.lora_tie_direct_routed:
                    lora_kwargs["tie_direct_routed"] = True
                lora_summaries.append(apply_lora(layer, **lora_kwargs))
                lora_applied_layers.append(layer_id)
            elif use_lora and cfg.lora_freeze_base:
                _freeze_skipped_lora_layer(layer, cfg.lora_train_bias)
            if use_lora and cfg.lora_fsdp_nest_frozen:
                # No-op for fully frozen (skipped) layers; see the docstring.
                wrap_frozen_submodules(layer, cfg.lora_fsdp_nest_frozen_min_numel)
            self.layers.append(wrap(layer))

        output_layer = TransformerOutputLayer(cfg)
        if use_lora and cfg.lora_freeze_base:
            output_layer.requires_grad_(False)
            if cfg.lora_train_bias == "all":
                for name, param in output_layer.named_parameters():
                    if name.endswith(".bias"):
                        param.requires_grad = True
        self.output = wrap(output_layer)
        self.rectifier = None
        if cfg.rectifier_type != "none":
            from xllm.modules.rectifier import RectifierHead

            if self.context_parallel_size != 1:
                raise ValueError("Native rectifier currently requires CP=1")
            if not use_lora or not cfg.lora_freeze_base:
                raise ValueError("Native rectifier requires frozen-base LoRA")
            tp_size = get_model_parallel_world_size()
            output_size = output_layer.output_size
            if output_size != self.vocab_size:
                raise ValueError(
                    f"Native rectifier needs output_size == vocab_size, got {output_size} vs {self.vocab_size}"
                )
            rectifier = RectifierHead(
                self.vocab_size,
                self.model_dim,
                cfg.rectifier_rank,
                cfg.rectifier_type,
                cfg.rectifier_seed,
                tp_rank=get_model_parallel_rank() if tp_size > 1 else 0,
                tp_size=tp_size,
            )
            if tp_size > 1:
                # W2 is split over the vocabulary like the output layer; the rest
                # is replicated and its gradient must be summed over TP by the
                # trainer (sum_tp_replicated_lora_grads) before clipping.
                for parameter in rectifier.tp_replicated_parameters():
                    mark_tensor_parallel_replicated(parameter)
                    mark_tp_grad_sum(parameter)
            self.rectifier = wrap(rectifier)
        self.confidence_head = None
        if float(cfg.confidence_head_alpha) > 0.0:
            from xllm.modules.rectifier import AcceptRatePredictor

            if cfg.confidence_head_with_rectifier and self.rectifier is None:
                raise ValueError("confidence_head_with_rectifier requires rectifier_type != 'none'")
            if (
                cfg.confidence_head_with_rectifier
                and get_model_parallel_world_size() > 1
                and not cfg.confidence_head_detach_features
            ):
                # The head would send the same W1 gradient from every TP rank,
                # which the TP gradient sum of W1 would then count twice.
                raise ValueError("confidence_head_with_rectifier under TP>1 requires confidence_head_detach_features")
            input_dim = self.model_dim
            if cfg.confidence_head_with_rectifier:
                input_dim += int(cfg.rectifier_rank)
            self.confidence_head = wrap(AcceptRatePredictor(
                input_dim,
                seed=cfg.confidence_head_seed,
            ))
        if lora_summaries:
            self.lora_param_count = sum(int(summary["lora_params"]) for summary in lora_summaries)
            self.lora_summary = {
                "enabled": True,
                "replaced_modules": sum(int(summary["replaced_modules"]) for summary in lora_summaries),
                "lora_params": self.lora_param_count,
                "applied_layers": lora_applied_layers,
                "skipped_layers": sorted(lora_skip_layers),
            }

    def forward(
        self,
        tokens: Optional[Tensor] = None,
        multi_segments: bool = False,
        targets: Optional[Tensor] = None,
        token_mask: Optional[Tensor] = None,
        moe_router_load_balancing_type: Optional[str] = None,
        deterministic: bool = True,
        cache: Optional[List[Tuple[Tensor, Tensor, int]]] = None,
        gather_all_context_losses: bool = True,
        discard_kv_length: int = 0,
        position_ids: Optional[Tensor] = None,
        attention_mask: Optional[Any] = None,
        input_ids: Optional[Tensor] = None,
        block_mask: Optional[Any] = None,
        return_hidden_states: bool = False,
        lora_mask: Optional[Tensor] = None,
        lora_dropout_seed: Optional[int] = None,
    ):
        if tokens is None:
            if input_ids is None:
                raise ValueError("Transformer.forward requires tokens or input_ids.")
            tokens = input_ids
        elif input_ids is not None:
            raise ValueError("Pass tokens or input_ids, not both.")

        if _is_flex_block_mask(attention_mask):
            if block_mask is not None:
                raise ValueError("Pass FlexAttention BlockMask through either attention_mask or block_mask, not both.")
            block_mask = attention_mask
            attention_mask = None
        elif block_mask is not None and not (
            _is_flex_block_mask(block_mask) or isinstance(block_mask, HybridFlashFlexMask)
        ):
            raise TypeError("block_mask must be a BlockMask or HybridFlashFlexMask")

        if block_mask is not None and cache is not None:
            raise NotImplementedError("FlexAttention block_mask path does not support KV cache.")

        bsz, seq_len = tokens.shape

        # if targets is None:
        #     assert token_mask is None

        if multi_segments:
            if block_mask is not None:
                raise NotImplementedError("multi_segments cannot be combined with FlexAttention block_mask.")
            assert cache is None
            bos_mask = torch.eq(tokens, self.bos_id)
            segments = self.get_segment_arg(bos_mask)
        else:
            segments = None

        if self.training:
            assert cache is None, "training model does not support kv cache."
            assert seq_len % self.context_parallel_size == 0
            seq_len = seq_len // self.context_parallel_size
            assert seq_len % self.chunk_size == 0
            cache_len = seq_len * self.context_parallel_rank
            start = self.context_parallel_rank * seq_len
            end = (self.context_parallel_rank + 1) * seq_len
            tokens = tokens[:, start:end]
            if targets is not None:
                targets = targets[:, start:end]
                token_mask = token_mask[:, start:end] if token_mask is not None else None
            if position_ids is not None:
                position_ids = position_ids[:, start:end]
            if lora_mask is not None:
                lora_mask = lora_mask[:, start:end]
        else:
            assert self.context_parallel_size == 1, "inference mode does not support context parallel."
            if cache is not None and isinstance(cache[0], PreallocatedKVCache):
                # Slots in a preallocated cache are not sequence positions.
                if position_ids is None or attention_mask is None:
                    raise ValueError("PreallocatedKVCache requires position_ids and attention_mask.")
                cache_len = cache[0].count
            else:
                cache_len = 0 if cache is None else cache[0][-1] - discard_kv_length

        if lora_mask is not None:
            if lora_mask.shape != tokens.shape:
                raise ValueError(f"lora_mask shape {lora_mask.shape} != local tokens shape {tokens.shape}")
            lora_mask = lora_mask.to(device=tokens.device, dtype=torch.float32)

        lora_dropout_seed = synchronize_lora_dropout_seed(
            self,
            tokens.device,
            lora_dropout_seed,
        )
        lora_active_indices = None
        if lora_mask is not None and self.lora_sparse_mask_compute:
            lora_active_indices = torch.nonzero(
                lora_mask.reshape(-1), as_tuple=False
            ).flatten()

        # embeddings
        emb = self.embed(tokens)
        if self.emb_scale is not None:
            emb = emb * self.emb_scale

        x = memory_efficient_dropout(emb, self.dropout, self.training)
        # rope frequencies
        if self.rope is None:
            freq_cis = None
        elif position_ids is not None:
            freq_cis = self.rope.get_freqs_cis_by_position_ids(position_ids, x.device)
        else:
            freq_cis = self.rope.get_freqs_cis(cache_len, cache_len + seq_len, x.device)

        if block_mask is not None:
            attn_mask = None
        elif attention_mask is not None:
            attn_mask = attention_mask
        elif self.efficient_attn in ['swift', 'flash']:
            attn_mask = None
        else:
            attn_mask = torch.full((bsz, seq_len, seq_len + cache_len), float("-inf"), device=tokens.device)
            attn_mask = torch.triu(attn_mask, diagonal=cache_len + 1).type_as(x)

        aux_loss_sum = None
        grad_enabled = torch.is_grad_enabled()
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            layer_dropout_seed = (
                None
                if lora_dropout_seed is None
                else derive_lora_dropout_seed(lora_dropout_seed, i)
            )

            def layer_lora_context_fn(
                layer=layer,
                mask=lora_mask,
                active_indices=lora_active_indices,
                dropout_seed=layer_dropout_seed,
                router_kl_state=get_router_kl_context(),
            ):
                @contextmanager
                def layer_context():
                    with lora_runtime(layer, mask=mask, active_indices=active_indices, dropout_seed=dropout_seed):
                        with use_router_kl_context(router_kl_state):
                            yield

                return layer_context(), layer_context()

            # torch.utils.checkpoint (use_reentrant=False) does not enter context_fn
            # when grad mode is off, and lora_mask reaches the LoRA layers only through
            # that context_fn. Checkpointing saves nothing without grad anyway, so use
            # the plain path there; otherwise LoRA would hit every token at inference.
            checkpoint_this_layer = grad_enabled and should_checkpoint_transformer_layer(
                self.layerwise_ckpt, self.layerwise_ckpt_skip_interval, i, self.layerwise_ckpt_every
            )
            if checkpoint_this_layer:
                checkpoint_kwargs = {"use_reentrant": False, "preserve_rng_state": True}
                if lora_mask is not None or layer_dropout_seed is not None or get_router_kl_context() is not None:
                    checkpoint_kwargs["context_fn"] = layer_lora_context_fn
                x, aux_loss, layer_cache = checkpoint(
                    layer, x, freq_cis, attn_mask, segments, moe_router_load_balancing_type, deterministic,
                    layer_cache, discard_kv_length, block_mask, lora_mask,
                    **checkpoint_kwargs,
                )
            else:
                with lora_runtime(
                    layer,
                    mask=lora_mask,
                    active_indices=lora_active_indices,
                    dropout_seed=layer_dropout_seed,
                ):
                    x, aux_loss, layer_cache = layer(
                        x, freq_cis, attn_mask, segments,
                        moe_router_load_balancing_type, deterministic,
                        layer_cache, discard_kv_length=discard_kv_length,
                        block_mask=block_mask, lora_mask=lora_mask,
                    )

            if aux_loss is not None:
                aux_loss_sum = aux_loss if aux_loss_sum is None else aux_loss_sum + aux_loss

            if cache is not None:
                cache[i] = layer_cache

        if return_hidden_states:
            return x, aux_loss_sum, cache

        if self.layerwise_ckpt and grad_enabled:
            logits_or_loss = checkpoint(
                self.output, x, targets, token_mask, use_reentrant=False, preserve_rng_state=True
            )
        else:
            logits_or_loss = self.output(x, targets, token_mask)

        if targets is not None and gather_all_context_losses:
            logits_or_loss = gather_from_context_parallel_region(logits_or_loss)

        return logits_or_loss, aux_loss_sum, cache

    def support_multi_segments_with_cache(self) -> bool:
        return False

    def get_segment_arg(self, bos_mask):
        bsz, seq_len = bos_mask.shape
        seq_len = seq_len // self.context_parallel_size
        start = self.context_parallel_rank * seq_len
        end = (self.context_parallel_rank + 1) * seq_len
        if self.efficient_attn == 'flash':
            if self.context_parallel_size > 1:
                assert bsz == 1, f"Flash attention does not support context parallel w. bsz {bsz} > 1"
            # query seqlens
            bos_idx_q = torch.nonzero(F.pad(bos_mask[:, (start + 1):end], (1, 0), value=1))
            cu_seqlens_q = bos_idx_q[:, 0] * seq_len + bos_idx_q[:, 1]
            cu_seqlens_q = F.pad(cu_seqlens_q, (0, 1), value=bsz * seq_len)
            max_seqlen_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item()
            # key seqlens
            bos_idx_k = torch.nonzero(F.pad(bos_mask[:, 1:end], (1, 0), value=1))
            cu_seqlens_k = bos_idx_k[:, 0] * end + bos_idx_k[:, 1]
            cu_seqlens_k = F.pad(cu_seqlens_k, (0, 1), value=bsz * end)
            num_q_seqs = cu_seqlens_q.shape[0]
            cu_seqlens_k = cu_seqlens_k[-num_q_seqs:]
            offset = cu_seqlens_k[0]
            cu_seqlens_k = cu_seqlens_k - offset
            max_seqlen_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item()
            total_seqlen_k = cu_seqlens_k[-1].item()
            return cu_seqlens_q.int(), cu_seqlens_k.int(), max_seqlen_q, max_seqlen_k, total_seqlen_k
        elif self.efficient_attn == 'swift':
            segment_idx = torch.cumsum(bos_mask, dim=-1)
            # B x L1
            q_segment_idx = segment_idx[:, start:end]
            # B x L2
            k_segment_idx = segment_idx[:, :end]
            return q_segment_idx, k_segment_idx, 0, 0, 0
        else:
            assert self.efficient_attn is None
            segment_idx = torch.cumsum(bos_mask, dim=-1)
            # B x L1
            q_segment_idx = segment_idx[:, start:end]
            # B x L2
            k_segment_idx = segment_idx[:, :end]
            # B x L1 x L2
            seg_mask = torch.ne(q_segment_idx.unsqueeze(2), k_segment_idx.unsqueeze(1))
            return seg_mask

    def num_parameters(self):
        embed_params = self.model_dim * self.vocab_size * 2
        attn_params_per_block = self.model_dim * (self.num_heads + self.num_kv_heads) * self.head_dim * 2
        if self.apply_attn_gate:
            attn_params_per_block += self.model_dim * self.num_heads * self.head_dim
        norm_params_per_block = self.model_dim * (2 if self.apply_rmsnorm else 4)
        if self.qknorm:
            norm_params_per_block += self.head_dim * (self.num_heads + self.num_kv_heads)
        ffn_params_per_block = self.model_dim * self.ffn_hidden_dim * (3 if self.swiglu else 2)
        activated_params = norm_params_per_block * self.num_layers
        activated_params += (attn_params_per_block + ffn_params_per_block) * self.num_dense_layers + embed_params
        total_params = activated_params
        if self.num_values > 0:
            mova_qko_params = self.model_dim * (self.num_heads * 2 + self.num_kv_heads) * self.head_dim
            if self.apply_attn_gate:
                mova_qko_params += self.model_dim * self.num_heads * self.head_dim
            routed_value_params = self.model_dim * self.num_kv_heads * self.head_dim * self.num_values
            activated_value_params = self.model_dim * self.num_kv_heads * self.head_dim * self.num_activated_values
            router_params = self.model_dim * self.num_values
            activated_params += (mova_qko_params + activated_value_params + router_params) * (self.num_layers - self.num_dense_layers)
            total_params += (mova_qko_params + routed_value_params + router_params) * (self.num_layers - self.num_dense_layers)
        else:
            activated_params += attn_params_per_block * (self.num_layers - self.num_dense_layers)
            total_params += attn_params_per_block * (self.num_layers - self.num_dense_layers)
        if self.num_experts > 0:
            shared_expert_params = self.model_dim * self.expert_inter_dim * self.num_shared_experts * 3
            routed_expert_params = self.model_dim * self.expert_inter_dim * self.num_experts * 3
            activated_expert_params = self.model_dim * self.expert_inter_dim * self.num_activated_experts * 3
            router_params = self.model_dim * self.num_experts
            activated_params += (shared_expert_params + activated_expert_params + router_params) * (self.num_layers - self.num_dense_layers)
            total_params += (shared_expert_params + routed_expert_params + router_params) * (self.num_layers - self.num_dense_layers)
        # final norm
        activated_params += self.model_dim * (1 if self.apply_rmsnorm else 2)
        total_params += self.model_dim * (1 if self.apply_rmsnorm else 2)
        lora_params = getattr(self, "lora_param_count", 0)
        activated_params += lora_params
        total_params += lora_params
        return total_params, activated_params, embed_params

    def tflops_per_token(self, seq_len: int):
        expansion_factor = 6
        embed_flops = self.model_dim + self.vocab_size
        logits_flops = self.model_dim * self.vocab_size
        norm_flops = self.model_dim * (4 if self.apply_rmsnorm else 8)
        if self.qknorm:
            norm_flops += self.head_dim * (self.num_heads + self.num_kv_heads) * 2
        attn_flops = self.model_dim * (self.num_heads + self.num_kv_heads) * self.head_dim * 2
        if self.apply_attn_gate:
            attn_flops += self.model_dim * self.num_heads * self.head_dim
        attn_flops += self.num_heads * self.head_dim * seq_len
        ffn_flops = self.model_dim * self.ffn_hidden_dim * (3 if self.swiglu else 2)
        # MoE & MoVA
        mova_flops = self.model_dim * (self.num_heads * 2 + self.num_kv_heads) * self.head_dim
        if self.apply_attn_gate:
            mova_flops += self.model_dim * self.num_heads * self.head_dim
        mova_flops += self.model_dim * self.num_kv_heads * self.head_dim * self.num_activated_values
        mova_flops += self.model_dim * self.num_values
        mova_flops += self.num_heads * self.head_dim * seq_len
        moe_flops = self.model_dim * self.expert_inter_dim * (self.num_activated_experts + self.num_shared_experts) * 3
        moe_flops += self.model_dim * self.num_experts

        total_tflops = embed_flops + logits_flops + norm_flops
        total_tflops += self.num_layers * norm_flops
        total_tflops += self.num_dense_layers * (attn_flops + ffn_flops)
        total_tflops += (self.num_layers - self.num_dense_layers) * (moe_flops + (mova_flops if self.num_values > 0 else attn_flops))
        total_tflops = total_tflops * expansion_factor / 10**12
        return total_tflops


# register some models configurations
# fmt: off


# Dense K2 Aurora 1B checkpoint with the exact static YaRN configuration used
# by the original exported checkpoint config.
ConfStore["k2aurora-1B-yarn"] = ModelConf(
    arch='transformer', num_layers=28, model_dim=1536, num_heads=32, num_kv_heads=8, head_dim=64,
    rope_head_dim=64, rope_base=1000000, rope_type='yarn', rope_scaling_factor=16.0,
    rope_original_max_position_embeddings=8192, rope_attention_factor=1.2772588722239782,
    rope_beta_fast=128.0, rope_beta_slow=4.0, rope_truncate=True,
    ffn_hidden_dim=5120, swiglu=True, apply_rmsnorm=True, layernorm_num_groups=1, norm_eps=1e-6)


# K2 models

ConfStore["k2v3-4B"] = ModelConf(arch='transformer', num_layers=36, model_dim=2560, num_heads=32, num_kv_heads=8, head_dim=128,
                                 rope_base=500000, ffn_hidden_dim=10240, swiglu=True, apply_rmsnorm=True, layernorm_num_groups=2)

ConfStore["k2v3-7B"] = ModelConf(arch='transformer', num_layers=36, model_dim=4096, num_heads=32, num_kv_heads=8, head_dim=128,
                                 rope_base=500000, ffn_hidden_dim=12288, swiglu=True, apply_rmsnorm=True, layernorm_num_groups=4)


ConfStore["k2mova-36B-a4B"] = ModelConf(arch='transformer', num_layers=48, num_dense_layers=3, model_dim=2560,
                                        num_heads=32, num_kv_heads=8, head_dim=128, rope_base=500000, ffn_hidden_dim=6144,
                                        swiglu=True, num_values=64, num_activated_values=4,
                                        num_experts=100, num_activated_experts=8, num_shared_experts=1, expert_inter_dim=768,
                                        moe_router_score_func='sigmoid', moe_router_bias=True, moe_router_bias_update_rate=1e-3,
                                        moe_router_scaling_factor=2.5, apply_rmsnorm=True, layernorm_num_groups=2)


ConfStore["k2moe-375B-a23B"] = ModelConf(arch='transformer', num_layers=61, num_dense_layers=3, model_dim=6144, num_heads=48, num_kv_heads=8,
                                         rope_head_dim=64, rope_base=500000, ffn_hidden_dim=16384, swiglu=True,
                                         num_experts=192, num_activated_experts=8, num_shared_experts=1, expert_inter_dim=1792,
                                         moe_router_score_func='sigmoid', moe_router_bias=True, moe_router_bias_update_rate=1e-3,
                                         moe_router_scaling_factor=2.5, apply_rmsnorm=True, layernorm_num_groups=1)

