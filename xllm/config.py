from dataclasses import dataclass
from logging import getLogger
from typing import Optional
from pathlib import Path
from typing import List
import os
import json

from xllm.configuration import Config
from xllm.distributed import (
    model_parallel_is_initialized,
    get_data_parallel_world_size,
    get_data_parallel_rank,
    get_context_parallel_rank,
    get_model_parallel_rank
)
from xllm.utils import get_default_training_half


logger = getLogger()


def parse_layer_id_ranges(spec: Optional[str], num_layers: int) -> List[int]:
    """Parse a comma-separated layer-id/range spec such as "0,2,12-23"."""
    if spec is None:
        return []
    spec = str(spec).strip()
    if not spec:
        return []
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive when parsing layer ids, got {num_layers}")

    layer_ids = set()
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            raise ValueError(f"Empty layer id entry in spec: {spec!r}")
        if "-" in item:
            bounds = [part.strip() for part in item.split("-")]
            if len(bounds) != 2 or not bounds[0] or not bounds[1]:
                raise ValueError(f"Invalid layer id range {item!r} in spec: {spec!r}")
            start, end = int(bounds[0]), int(bounds[1])
            if start > end:
                raise ValueError(f"Invalid descending layer id range {item!r} in spec: {spec!r}")
            values = range(start, end + 1)
        else:
            values = [int(item)]

        for layer_id in values:
            if layer_id < 0 or layer_id >= num_layers:
                raise ValueError(
                    f"Layer id {layer_id} out of range [0, {num_layers}) in spec: {spec!r}"
                )
            layer_ids.add(layer_id)

    return sorted(layer_ids)


@dataclass
class TokenizerConf(Config):
    # config for processing different types of data
    type: str = 'llama2'
    path: Optional[str] = None
    num_reserved_special_tokens: int = 0  # used for placeholder tokens
    data_tokenized: bool = False  # read already tokenized data

    @property
    def tokenizer_path(self) -> str:
        assert self.path is not None
        return self.path


@dataclass
class SingleJSONLIteratorConfig(Config):
    buffer_size: int = 64  # read enough tokens to build `buffer_size` batches


@dataclass
class MultiJSONLIteratorConfig(Config):
    buffer_size: int = 512  # read enough tokens to build `buffer_size` sequences
    multiprocess: bool = True  # enable multiprocess
    max_precompute: int = 20  # maximum number of batches to precompute
    packing_type: str = "normal"
    debug_data_source: str = "false" # enable data source logging


@dataclass
class ArrowIteratorConfig(Config):
    """Config for ArrowIterator: reads pre-tokenized HF arrow shards (block-diffusion data)."""
    data_dir: str = ""   # path to directory containing .arrow shard files
    shuffle_shards: bool = False  # seeded permutation of shard order (breaks contiguous-source regimes)
    shuffle_seed: int = 0         # seed for the shard-order permutation


@dataclass
class RolloutJSONLIteratorConfig(Config):
    """Config for RolloutJSONLIterator: reads prompt+rollout .jsonl for block-diffusion block-diffusion."""
    data_file: str = ""        # path to a single .jsonl file
    shuffle: bool = False      # shuffle sample order (seeded)
    shuffle_seed: int = 42


@dataclass
class MultiRolloutJSONLIteratorConfig(Config):
    """Config for MultiRolloutJSONLIterator: mixes multiple rollout .jsonl files by weight.
    data format: "path1.jsonl:1.0,path2.jsonl:2.0,path3.jsonl:1.0"
    """
    data: str = ""             # comma-separated "path:weight" entries
    shuffle: bool = True       # shuffle sample order within each file
    shuffle_seed: int = 42


@dataclass
class SlurmConf(Config):
    is_slurm_job: bool = False
    global_rank: int = -1
    world_size: int = -1

    # slurm parameters for async eval jobs
    partition: Optional[str] = None
    account: Optional[str] = None
    qos: Optional[str] = None
    mem_gb: Optional[int] = None
    time: int = 3 * 24 * 60  # 3 days for default
    timeout_min: int = 3 * 24 * 60  # 3 days for default
    gpus_per_node: int = 8
    cpus_per_task: int = 10
    additional_params: Optional[str] = None

    def set_values(self, is_slurm_job, global_rank, world_size):
        self.is_slurm_job = is_slurm_job
        self.global_rank = global_rank
        self.world_size = world_size

    @property
    def is_master(self) -> bool:
        return self.global_rank == 0

    def __post_init__(self):
        if self.additional_params is not None:
            json.loads(self.additional_params)


@dataclass
class OptimConf(Config):
    lr: float = 1e-3
    warmup: int = 2000
    weight_decay: float = 0.1
    epsilon: float = 1e-8
    beta1: float = 0.9
    beta2: float = 0.98
    clip: float = 1.0
    scheduler: str = "cosine"
    lr_init_ratio: float = 1e-4
    lr_end_ratio: float = 0.01
    cycles: float = 1.0
    wsd_decay_steps: Optional[int] = None
    wsd_decay_style: str = 'cosine'

    def __post_init__(self):
        assert self.scheduler in ['linear', 'cosine', 'constant', 'wsd']
        assert self.warmup >= 0
        if self.scheduler == 'wsd':
            assert self.wsd_decay_steps is not None and self.wsd_decay_steps >= self.warmup


@dataclass
class ModelConf(Config):
    arch: str = "transformer"
    num_layers: int = 8
    model_dim: int = 1024
    num_heads: int = 1
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    qknorm: bool = False
    # q/k RMSNorm backward from the saved output (divides by the gain) when true, the
    # historical behaviour; false saves the input instead (needed when gains can be ~0).
    qknorm_memory_efficient: bool = True
    apply_attn_gate: bool = False
    attn_gate_func: str = 'silu'
    gate_channels_per_head: int = 16
    apply_bias_term: bool = True
    ffn_hidden_dim: int = 2048
    # MoE & MoVA
    num_values: int = 0
    num_activated_values: int = 0
    mova_backend: str = 'sequential'
    moe_permutation_backend: str = 'torch'
    num_experts: int = 0
    num_activated_experts: int = 0
    num_shared_experts: int = 0
    num_dense_layers: Optional[int] = None
    expert_inter_dim: int = 0
    moe_router_score_func: str = 'sigmoid'
    moe_router_bias: bool = False
    moe_router_bias_update_rate: Optional[float] = None
    moe_router_scaling_factor: Optional[float] = None
    moe_expert_backend: str = 'sequential'
    # CEMA
    cema_ndim: int = 16
    cema_backend: str = 'cub'
    chunk_size: int = 2048
    efficient_attn: Optional[str] = None
    init_mode: str = 'he'
    init_std: Optional[float] = None
    init_embed_std: Optional[float] = None
    init_logits_std: Optional[float] = None
    # input & output
    vocab_size: int = -1  # defined later by tokenizer
    output_size: int = -1
    # normalization
    timenorm_num_groups: int = 32
    timenorm_beta1: float = 0.999
    timenorm_beta2: float = 0.9999
    layernorm_num_groups: int = 1
    memory_efficient_norm: bool = False
    norm_affine: bool = True
    norm_eps: float = 1e-6
    apply_rmsnorm: bool = False
    two_hop_residual: bool = False
    # rope base
    rope_base: float = 100000
    rope_head_dim: Optional[int] = None
    # Optional long-context RoPE scaling.  Keep ``default`` as the default so
    # existing model configs and launchers retain their historical behavior.
    rope_type: str = "default"
    rope_scaling_factor: float = 1.0
    rope_original_max_position_embeddings: int = 0
    rope_attention_factor: float = 1.0
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_truncate: bool = True
    # dropout rates
    dropout: float = 0.0
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    #
    swiglu: bool = False
    rescale_nffn: bool = False
    scale_emb: bool = False
    layerwise_ckpt: bool = False
    layerwise_ckpt_skip_interval: int = 0
    layerwise_ckpt_every: int = 0  # if >0, checkpoint only every Nth layer (overrides skip_interval)
    ffn_chunk_size: int = 0  # if >0, run FFN projections in sequence chunks to lower peak activation memory

    # LoRA fine-tuning
    rectifier_type: str = "none"  # Opt-in native BBQ TV/L1 rectifier.
    rectifier_rank: int = 256
    rectifier_seed: int = 42
    confidence_head_alpha: float = 0.0  # Weight for BCE against TV-derived accept probability.
    confidence_head_with_rectifier: bool = True
    confidence_head_detach_features: bool = True
    confidence_head_seed: int = 42
    lora_rank: int = 0
    lora_sparse_mask_compute: bool = False
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_targets: str = (
        "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
        "wq,wk,wv,wo,fc1,fc2,fc3"
    )
    lora_skip_layer_ids: str = ""
    # per_expert: MoVA value experts get one LoRA adapter each (grouped A/B).
    # shared: one adapter per layer shared by every value expert, applied per
    # routed slot; also enables the "experts" target, which adds one shared
    # adapter to the gate/up/down projections of the routed FFN experts.
    lora_expert_mode: str = "per_expert"
    # true (needs the "experts" target): the direct expert of each MoE layer (moe.fc1/fc2/fc3,
    # for the projections in lora_targets) uses the routed experts' shared adapter of that
    # layer instead of adapters of its own (xllm.lora_sharded.TiedDirectExpertLoRA).
    lora_tie_direct_routed: bool = False
    lora_freeze_base: bool = True
    lora_train_bias: str = "none"
    # Wrap each maximal all-frozen submodule of a transformer layer holding at
    # least lora_fsdp_nest_frozen_min_numel elements (LoRA base_layer weights,
    # routed experts, ...) as its own nested FSDP unit. The layer's outer flat
    # parameter then holds mostly LoRA tensors, so FSDP's even 1/N split
    # spreads the trainable elements (optimizer state and step) over all
    # shards instead of piling them on shard 0, and frozen weights stop
    # receiving dense flat-param gradients. Layers with no trainable
    # parameters (e.g. those in lora_skip_layer_ids) stay single frozen units.
    # Parameter FQNs (hence DCP model and optimizer checkpoints) are
    # unchanged; the per-rank flat-param layout is not, so non-DCP optimizer
    # checkpoints are only loadable with the same setting. Off by default: it
    # balances optimizer state and lowers peak memory but adds per-step
    # overhead from the extra FSDP units.
    lora_fsdp_nest_frozen: bool = False
    lora_fsdp_nest_frozen_min_numel: int = 1 << 19

    fused_block: bool = False
    recompute_cema: bool = False
    recompute_q: bool = False
    recompute_v: bool = False
    recompute_attention: bool = False
    recompute_awk: bool = False
    recompute_fc1_out: bool = False
    recompute_fc3_out: bool = False
    recompute_router: bool = False
    recompute_logits: bool = False

    def __post_init__(self):
        assert self.arch in ['transformer']

        if self.arch == 'transformer':
            if self.fused_block and self.qknorm:
                assert self.recompute_v and self.recompute_q, "QK-norm w. fused block requires qkv re-computation."

        if self.num_kv_heads is not None:
            assert self.num_heads % self.num_kv_heads == 0

        assert self.attn_gate_func in ['silu', 'softplus']

        if self.num_values > 0:
            assert 0 < self.num_activated_values <= self.num_values
            assert self.num_experts > 0, "MoVA requires MoE."

        if self.num_experts > 0:
            assert 0 < self.num_activated_experts <= self.num_experts
            assert self.num_dense_layers is None or self.num_dense_layers < self.num_layers
            assert self.expert_inter_dim > 0
            assert self.moe_router_score_func in ['softmax', 'sigmoid']
            if self.moe_router_bias:
                assert self.moe_router_bias_update_rate > 0.0, f"Invalid MoE router bias update rate: {self.moe_router_bias_update_rate}"
        else:
            assert self.num_dense_layers is None

        assert self.timenorm_num_groups <= 256

        assert self.rope_type in ["default", "yarn"]
        assert self.rope_base > 0
        assert self.rope_attention_factor > 0
        if self.rope_type == "yarn":
            assert self.rope_scaling_factor > 1.0
            assert self.rope_original_max_position_embeddings > 0
            assert self.rope_beta_fast > 0
            assert self.rope_beta_slow > 0

        assert 0 <= self.dropout < 1
        assert 0 <= self.attention_dropout < 1
        assert 0 <= self.hidden_dropout < 1
        assert self.ffn_chunk_size >= 0
        assert self.rectifier_type in ["none", "vanilla", "gated"]
        assert self.rectifier_rank > 0
        assert self.rectifier_seed >= 0
        assert self.confidence_head_alpha >= 0.0
        assert self.confidence_head_seed >= 0
        assert self.lora_rank >= 0
        assert self.layerwise_ckpt_skip_interval >= 0
        if self.layerwise_ckpt_skip_interval:
            assert self.layerwise_ckpt
        assert self.layerwise_ckpt_every >= 0
        if self.layerwise_ckpt_every:
            assert self.layerwise_ckpt
        if self.lora_sparse_mask_compute:
            assert self.lora_dropout == 0.0
        assert 0 <= self.lora_dropout < 1
        assert self.lora_train_bias in ["none", "all"]
        assert self.lora_expert_mode in ["per_expert", "shared"], \
            f"Unknown lora_expert_mode: {self.lora_expert_mode}"
        lora_target_names = [t.strip() for t in self.lora_targets.split(",") if t.strip()]
        if self.lora_rank > 0 and "experts" in lora_target_names:
            assert self.lora_expert_mode == "shared", \
                "The LoRA target 'experts' requires lora_expert_mode=shared"
        if self.lora_rank > 0 and self.lora_tie_direct_routed:
            assert "experts" in lora_target_names, \
                "lora_tie_direct_routed requires the LoRA target 'experts'"
            assert any(t in lora_target_names for t in ("fc1", "fc2", "fc3")), \
                "lora_tie_direct_routed needs fc1/fc2/fc3 in lora_targets (the direct-expert projections to tie)"
        if self.lora_rank > 0:
            assert self.lora_alpha > 0.0
            assert len(self.lora_targets) > 0
            parse_layer_id_ranges(self.lora_skip_layer_ids, self.num_layers)
            assert not self.fused_block, "LoRA is not supported with fused transformer blocks."
        if self.lora_fsdp_nest_frozen:
            assert self.lora_rank > 0 and self.lora_freeze_base, \
                "lora_fsdp_nest_frozen requires LoRA with lora_freeze_base=true"
            assert self.lora_fsdp_nest_frozen_min_numel >= 0

        assert self.efficient_attn in [None, "swift", "flash", "fused"]
        assert self.mova_backend in ['sequential', 'nested', 'torch', 'te']
        assert self.moe_permutation_backend == 'torch'
        assert self.moe_expert_backend in ['sequential', 'nested', 'torch', 'te']

        if self.fused_block:
            assert not self.layerwise_ckpt, 'disable layer-wise checkpointing when using fused block'
            assert self.efficient_attn is not None, 'requiring efficient attention when using fused block'


@dataclass
class DiffusionConf(Config):
    loss_scale: float = 0.5
    loss_type: str = "ce"
    block_size: int = 32
    weighting: bool = False
    ar_loss_scale: float = 1.0
    causal_start: float = -1.0
    causal_end: float = -1.0

    def __post_init__(self):
        assert self.loss_scale >= 0.0, f"loss_scale must be non-negative, got {self.loss_scale}"
        assert self.loss_type in ["ce", "fwd_kl", "bwd_kl"], f"Unsupported loss_type: {self.loss_type}"
        assert self.block_size > 0, f"block_size must be positive, got {self.block_size}"
        assert self.causal_start <= self.causal_end, f"causal_start must be less than or equal to causal_end, got {self.causal_start} and {self.causal_end}"


@dataclass
class BlockDiffConf(Config):
    """block-diffusion (block-diffusion) training config. Only used when iter_type='arrow'."""
    enabled: bool = False
    block_size: int = 8           # SDAR block_size; must match the loaded model's config
    # Acceptance-proxy grouping: 0 for the first stage; otherwise the preceding block size.
    previous_block_size: int = 0
    mini_block_size: int = 0      # legacy cyclic-noising only: mini-block size; block_size must be a multiple of it. 0 = unused (single-level bbq/blockdiff path).
    kl_loss_scale: float = 1.0    # legacy cyclic-noising only: fixed weight for KL(noisy||clean.detach), analogous to diffusion.loss_scale.
    causal_start: float = -1.0    # legacy cyclic-noising only: min global answer right-shift ratio; <0 disables.
    causal_end: float = -1.0      # legacy cyclic-noising only: max global answer right-shift ratio; <0 disables.
    clean_ratio_start: float = 0.0 # legacy cyclic-noising only: min per-mini-block clean ratio.
    clean_ratio_end: float = 1.0   # legacy cyclic-noising only: max per-mini-block clean ratio.
    loss_mode: str = "legacy"      # legacy BBQ only: legacy or opt-in ce_kl_tv.
    ce_alpha: float = 0.5         # legacy trainer field; cyclic-noising does not use it.
    loss_auto_balance: bool = True # legacy trainer field; cyclic-noising uses fixed kl_loss_scale.
    ce_alpha_scale: float = 1.0   # legacy native BBQ only: multiplier on auto-balanced CE term.
    tv_loss_weight: float = 0.0   # BBQ full-vocab L1 weight; 0 preserves old runs.
    tv_loss_type: str = "uniform" # Legacy BBQ TV selector; the native MoVA trainer uses uniform TV.
    tv_chunk_size: int = 2048     # legacy/HF BBQ: vocab chunk size for exact FP32 KL/TV/CE.
    ce_target: str = "label"      # legacy BBQ: label or teacher_argmax.
    alpha_balance_kl: str = "active" # legacy native BBQ: active, forward, backward, or sum KL used for alpha_hat.
    forward_kl_weight: float = 0.0  # legacy BBQ only: weight for KL(clean.detach || noisy).
    backward_kl_weight: float = 1.0 # legacy BBQ only: weight for KL(noisy || clean.detach).
    kl_position_weight_gamma: float = 0.0 # legacy BBQ only: <=0 disables block-position KL weighting.
    kl_fp32: bool = True        # BBQ trainers: compute KL log-softmax in fp32.
    kl_top_k: int = 0           # legacy/HF BBQ: teacher top-k support; native BBQ may use both sides.
    selective_logits_chunk_size: int = 2048 # native/HF BBQ: max selected hidden rows projected to vocab at once.
    checkpoint_kl_loss: bool = True # native/HF BBQ: recompute selected logits/KL in backward to reduce peak VRAM.
    kl_teacher_base_model: bool = False # BBQ trainers: base-only clean teacher for KL/TV.
    sparse_block_mask: bool = True # native BBQ trainers: build native FlexAttention BlockMask from sparse block metadata.
    noise: str = "uniform"        # "uniform" or "masking"
    mask_token_id: int = 151669   # only used when noise="masking"
    model_path: str = ""          # path to SDAR model directory (with modeling_sdar.py + weights)
    use_fsdp: bool = True         # if false, wrap the local SDAR model with DDP instead
    fp32_master: bool = True      # keep fp32 master weights + Adam states (bf16 compute via FSDP MixedPrecision); matches DeepSpeed ZeRO-2 baseline
    gradient_checkpointing: bool = False  # recompute per-layer activations in backward to fit longer seq_len (slower ~20-30%)


@dataclass
class ValidConf(Config):
    # tasks to evaluate
    ppl_files_str: str = ""  # comma separated list of files to eval PPL
    content_key: str = "text"  # the key in json for data content
    tasks_root_dir: str = ""  # tasks root directory
    tasks_str: str = ""  # comma separated list of tasks

    write_eval: bool = False
    batch_size: int = 32
    seq_len: int = 8192
    n_batches: int = -1  # number of batches used for PPL evaluation (< 0 for full evaluation)

    # decoding parameters
    use_sampling: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.0
    gen_seq_len: int = 8192
    window_size: int = 16
    # decoder used by generation tasks: "jacobi" (xllm.generation.generate) or
    # "masked" (xllm.decoding.masked: LoRA only on draft slots, base KV cache)
    decoder: str = "jacobi"
    draft_block_size: int = 2  # masked: draft block size (the checkpoint's training block size)
    decode_mode: str = "verified"  # masked: "verified" (lossless speculative) or "ar" (base greedy)
    stop_token: str = ""  # masked: extra end-of-generation token (string or id), e.g. an end-of-turn token
    noise_seed: int = 1234  # masked: seed for the uniform noise ids of draft slots
    decode_attn_impl: str = "sdpa"  # masked: "sdpa" or "eager" (fp32 reference) cache attention
    kv_slot_reuse: bool = True  # masked: overwrite never-valid draft KV slots (false only for debugging)
    ignore_eos: bool = False  # masked: ignore EOS / stop_token, emit exactly the max generation length

    # prompts for generation tests
    prompt_path: str = ""  # prompt path

    # for MATH - TODO clean that with params per task maybe ?
    majority_voting: int = 0
    random_fewshots: bool = False

    @property
    def ppl_files(self) -> List[str]:
        paths = [path for path in self.ppl_files_str.split(",") if len(path) > 0]
        return paths

    @property
    def tasks(self) -> List[str]:
        tasks = [task for task in self.tasks_str.split(",") if len(task) > 0]
        assert len(tasks) == len(set(tasks))
        if "mmlu" in set(tasks):
            from xllm.eval.task.mmlu import MMLUTask

            tasks = [t for t in tasks if t != "mmlu"] + list(MMLUTask.mmlu_tasks.keys())
        
        if "arabic_mmlu" in set(tasks):
            from xllm.eval.task.arabic_mmlu import ArabicMMLUTask

            tasks = [t for t in tasks if t != "arabic_mmlu"] + list(ArabicMMLUTask.arabic_mmlu_tasks.keys())
            
        if "needle_in_haystack" in set(tasks):
            from xllm.eval.task.needle_in_haystack import NeedleInHaystack

            tasks = [t for t in tasks if t != "needle_in_haystack"] + list(
                NeedleInHaystack.get_sub_tasks.keys()
            )

        if "ruler" in set(tasks):
            from xllm.eval.task.ruler import RulerTask
            
            tasks = [t for t in tasks if t != "ruler"] + list(
                RulerTask.get_sub_tasks.keys()
            )
        return tasks

    def should_do_eval(self):
        return len(self.ppl_files) > 0 or len(self.tasks) > 0

    def __post_init__(self):
        # decoding params
        assert self.decoder in ["jacobi", "masked"], self.decoder
        assert self.decode_mode in ["verified", "ar"], self.decode_mode
        assert self.decode_attn_impl in ["sdpa", "eager"], self.decode_attn_impl
        assert self.draft_block_size >= 1
        assert self.temperature >= 0
        assert self.top_k >= 0
        assert 0 <= self.top_p < 1

        # ppl files
        if len(self.ppl_files) > 0:
            assert len(self.ppl_files) == len(set(self.ppl_files))
            assert all(path.endswith(".jsonl") for path in self.ppl_files)
            assert all(Path(path).is_file() for path in self.ppl_files), self.ppl_files

        # tasks root dir
        if len(self.tasks_root_dir) > 0:
            assert os.path.isdir(self.tasks_root_dir), self.tasks_root_dir

        # task dirs
        for task in self.tasks:
            if task.startswith("math_"):
                task_dir = os.path.join(self.tasks_root_dir, "math")
            elif task.startswith("math-mini_"):
                task_dir = os.path.join(self.tasks_root_dir, "math-mini")
            elif task.startswith("human_eval_"):
                task_dir = os.path.join(self.tasks_root_dir, "human_eval")
            elif task.startswith("mbpp_"):
                task_dir = os.path.join(self.tasks_root_dir, "mbpp")
            else:
                task_dir = os.path.join(self.tasks_root_dir, task)
            assert os.path.isdir(task_dir), task_dir

        # generation task
        if self.prompt_path:
            assert self.prompt_path.endswith(".jsonl"), self.prompt_path
            assert os.path.isfile(self.prompt_path), self.prompt_path

@dataclass
class TrainerConf(Config):
    slurm: Optional[SlurmConf]
    model: ModelConf
    optim: OptimConf
    valid: ValidConf
    tokenizer: TokenizerConf
    diffusion: DiffusionConf
    blockdiff: BlockDiffConf
    iter_type: str
    iter_jsonl: SingleJSONLIteratorConfig
    iter_multi: MultiJSONLIteratorConfig
    iter_arrow: ArrowIteratorConfig
    iter_rollout_jsonl: RolloutJSONLIteratorConfig
    iter_multi_rollout_jsonl: MultiRolloutJSONLIteratorConfig

    # training data / iterator
    data: str = ""
    content_key: str = "text"  # the key in json for data content

    # dump dir
    dump_dir: str = ""

    # base model dir (load weights when not resuming from dump_dir checkpoints)
    base_model_dir: Optional[str] = None
    # if False, only load model weights from base_model_dir; ignore optimizer shards there
    base_model_load_optimizer: bool = True

    # parallelism
    model_parallel_size: int = 1
    context_parallel_size: int = 1
    fully_sharded_size: Optional[int] = None

    # logging
    disable_workers_print: bool = False
    disable_logging: bool = False
    enable_loss_tracker: bool = False

    # training hyps
    batch_size: int = 8
    seq_len: int = 8192
    multi_segments: bool = True
    deterministic: bool = True

    steps: int = 100000  # total number of training steps
    gradient_accumulation_steps: int = 1
    dtype: str = get_default_training_half()
    loss_rescaling: bool = False
    # Skip the optimizer step (and drop the gradients) when the grad norm is
    # NaN/inf; abort after this many consecutive skipped steps.
    max_consecutive_nonfinite_steps: int = 5

    # MoE hyps
    moe_router_load_balancing_type: Optional[str] = None
    moe_aux_loss_coeff: float = 0.0
    moe_z_loss_coeff: float = 0.0

    # fsdp parameters
    fp32_reduce_scatter: bool = True
    reshard_after_forward: bool = True
    forward_prefetch: bool = False

    log_freq: int = 10
    dump_freq: int = 1000
    eval_freq: int = 1000
    gc_collect_freq: int = 1000  # how often do we call gc.collect()
    sync_check_freq: int = 10000

    keep_n_last_checkpoints: int = 2  # keep the 2 latest checkpoint
    keep_eval_checkpoints: bool = False  # keep all ckpts used for evals
    # Also keep, permanently, every checkpoint whose step is a multiple of this
    # (never pruned by keep_n_last_checkpoints), so a run leaves a trail of
    # intermediate checkpoints to evaluate or roll back to. Must be a multiple of
    # dump_freq, otherwise no dump lands on it. -1 disables.
    keep_checkpoint_every: int = -1
    save_optimizer_state: bool = True  # save optimizer state in checkpoints; disable for smaller ckpts
    # LoRA runs re-serialise the entire frozen base on every dump (almost all of
    # the checkpoint), then load it back from MOVA_BASE_MODEL_DIR on resume.
    # That staging is what exhausts host RAM and kills the dump. Setting
    # this false keeps only the LoRA tensors. Ignored if the model exposes
    # no LoRA keys, so dense runs are unaffected. Default True = no change.
    save_base_weights: bool = True
    dcp_for_optimizer: bool = False  # saving optimizer state w. distributed checkpoint save
    reset_optimizer_on_mismatch: bool = False  # skip optimizer reload (fresh state) when shard count changes
    reset_optimizer_on_resume: bool = False  # keep model/data/step, but start with fresh optimizer state
    restart_scheduler_on_resume: bool = False  # apply optim.warmup to a fresh remaining-step schedule
    resume_data_after_consumed: bool = False  # continue after the last Arrow row stored in the checkpoint
    async_checkpointing: bool = False
    async_eval_ngpus: int = -1  # > 0 to have async eval

    # wandb
    log_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_name: Optional[str] = None  # run name in W&B UI; None → basename(dump_dir)

    # if yes, we do the finetuning continuing using pretrained dataloader position.
    # Only works if old data == new data
    restore_dataloader_position: bool = False

    # random seed
    seed: int = 1
    nccl_timeout: int = 1800

    cluster_check_level: int = 2

    @property
    def data_parallel_size(self) -> int:
        assert model_parallel_is_initialized()
        total_model_parallel_size = self.context_parallel_size * self.model_parallel_size
        assert self.slurm.world_size % total_model_parallel_size == 0
        size = self.slurm.world_size // total_model_parallel_size
        assert size == get_data_parallel_world_size()
        return size

    @property
    def data_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rank = self.slurm.global_rank // self.model_parallel_size // self.context_parallel_size
        assert rank == get_data_parallel_rank()
        return rank

    @property
    def context_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rid = (self.slurm.global_rank // self.model_parallel_size) % self.context_parallel_size
        assert rid == get_context_parallel_rank()
        return rid

    @property
    def model_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rid = self.slurm.global_rank % self.model_parallel_size
        assert rid == get_model_parallel_rank()
        return rid

    def __post_init__(self):
        # sanity checks
        assert self.iter_type in [
            "single_jsonl",
            "multi",
            "arrow",
            "rollout_jsonl",
        ]

        assert self.dtype in ["bf16", "fp16", "fp32"]
        if self.dtype == "fp16":
            assert self.loss_rescaling, "loss rescaling needed for fp16!"
        assert self.max_consecutive_nonfinite_steps >= 1, self.max_consecutive_nonfinite_steps

        # MoE
        if self.model.num_experts > 0:
            assert self.model.num_experts % self.model_parallel_size == 0, f"{self.model.num_experts}/{self.model_parallel_size}"
        if self.moe_router_load_balancing_type is not None:
            assert self.moe_router_load_balancing_type in ['dot', 'entropy']
            assert self.moe_aux_loss_coeff >= 0.0
        # freq checks
        assert self.dump_freq % self.log_freq == 0
        assert self.eval_freq < 0 or (self.eval_freq % self.log_freq == 0)
        assert self.keep_checkpoint_every < 0 or (
            self.keep_checkpoint_every > 0 and self.keep_checkpoint_every % self.dump_freq == 0
        ), f"keep_checkpoint_every={self.keep_checkpoint_every} must be a positive multiple of dump_freq={self.dump_freq}"

        # async eval
        if self.async_eval_ngpus > 0:
            assert self.keep_eval_checkpoints
            assert self.async_eval_ngpus % self.model_parallel_size == 0, "{}/{}".format(self.async_eval_ngpus, self.model_parallel_size)
        if self.async_eval_ngpus > 0 or self.keep_eval_checkpoints:
            # be sure that we dump for each eval
            assert self.eval_freq < 0 or (self.eval_freq % self.dump_freq == 0)

        assert self.seq_len % self.model.chunk_size == 0, f"{self.seq_len}/{self.model.chunk_size}"
        assert self.valid.seq_len % self.model.chunk_size == 0, f"{self.valid.seq_len}/{self.model.chunk_size}"

        assert self.model.num_heads % self.model_parallel_size == 0, f"{self.model.num_heads}/{self.model_parallel_size}"
        if self.model.arch == 'transformer':
            assert (
                self.model.layernorm_num_groups < self.model_parallel_size
                or self.model.layernorm_num_groups % self.model_parallel_size == 0
            ), \
                f"{self.model.layernorm_num_groups}/{self.model_parallel_size}"
