import abc
import math
from torch import nn
from xllm.config import ModelConf
from xllm.data.tokenizer import Tokenizer


class XLLModel(nn.Module):
    def __init__(self, cfg: ModelConf, tokenizer: Tokenizer):
        super().__init__()

        self.num_layers = cfg.num_layers
        assert cfg.vocab_size > 0
        self.vocab_size = cfg.vocab_size
        self.output_size = self.vocab_size if cfg.output_size == -1 else cfg.output_size

        self.model_dim = cfg.model_dim

        # heads & head dims
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_heads if cfg.num_kv_heads is None else cfg.num_kv_heads
        self.head_dim = cfg.model_dim // cfg.num_heads if cfg.head_dim is None else cfg.head_dim
        self.v_head_dim = self.head_dim if cfg.v_head_dim is None else cfg.v_head_dim
        self.rope_head_dim = self.head_dim if cfg.rope_head_dim is None else cfg.rope_head_dim
        assert 0 <= self.rope_head_dim <= self.head_dim
        self.apply_attn_gate = cfg.apply_attn_gate

        # hidden dim
        self.ffn_hidden_dim = cfg.ffn_hidden_dim
        self.swiglu = cfg.swiglu
        # MoE & MoVA
        self.num_values = cfg.num_values
        self.num_activated_values = cfg.num_activated_values
        self.num_experts = cfg.num_experts
        self.num_activated_experts = cfg.num_activated_experts
        self.num_shared_experts = cfg.num_shared_experts
        if self.num_experts == 0:
            assert cfg.num_dense_layers is None
            self.num_dense_layers = self.num_layers
        else:
            self.num_dense_layers = 0 if cfg.num_dense_layers is None else cfg.num_dense_layers
        self.expert_inter_dim = cfg.expert_inter_dim

        self.apply_rmsnorm = cfg.apply_rmsnorm

        self.dropout = cfg.dropout
        self.efficient_attn = cfg.efficient_attn
        self.emb_scale = math.sqrt(cfg.model_dim) if cfg.scale_emb else None
        self.layerwise_ckpt = cfg.layerwise_ckpt
        self.tokenizer = tokenizer

    @property
    def bos_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def eos_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def pad_id(self) -> int:
        return self.tokenizer.pad_id

    @abc.abstractmethod
    def support_multi_segments_with_cache(self) -> bool:
        raise NotImplemented

    @abc.abstractmethod
    def num_parameters(self):
        raise NotImplemented

    @abc.abstractmethod
    def tflops_per_token(self, seq_len: int):
        raise NotImplemented

