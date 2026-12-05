import math
from contextlib import contextmanager
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from xllm.modules.fused_ops.memory_efficient_dropout import (
    memory_efficient_dropout,
    memory_efficient_dropout_with_rng_state,
)
from xllm.parameter_layout import mark_tensor_parallel_replicated


_UINT64_MASK = (1 << 64) - 1
_POSITIVE_INT64_MASK = (1 << 63) - 1


def derive_lora_dropout_seed(base_seed: int, *components: int) -> int:
    """Deterministically derive an independent positive int64 seed."""
    value = int(base_seed) & _UINT64_MASK
    for component in components:
        value = (value + 0x9E3779B97F4A7C15 + int(component)) & _UINT64_MASK
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
        value ^= value >> 31
    return value & _POSITIVE_INT64_MASK


def _model_parallel_state():
    from xllm.distributed import (
        get_model_parallel_group,
        get_model_parallel_world_size,
    )

    return get_model_parallel_world_size(), get_model_parallel_group()


class _AllReduceModelParallelGradient(torch.autograd.Function):
    """Identity in forward; sum the backward gradient across the MP group."""

    @staticmethod
    def forward(ctx, input_: torch.Tensor) -> torch.Tensor:
        world_size, group = _model_parallel_state()
        ctx.world_size = world_size
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        if ctx.world_size == 1:
            return grad_output
        grad = grad_output.contiguous()
        torch.distributed.all_reduce(grad, group=ctx.group)
        return grad


def _sum_model_parallel_gradient(input_: torch.Tensor) -> torch.Tensor:
    return _AllReduceModelParallelGradient.apply(input_)


@torch.no_grad()
def _broadcast_model_parallel_parameter(parameter: nn.Parameter) -> None:
    world_size, group = _model_parallel_state()
    if world_size == 1:
        return
    src = torch.distributed.get_global_rank(group, 0)
    torch.distributed.broadcast(parameter, src=src, group=group)


@lru_cache(maxsize=1)
def _model_parallel_ops():
    from xllm.modules.model_parallel import (
        copy_to_model_parallel_region,
        gather_from_model_parallel_region,
        gather_copy_model_parallel_region,
        reduce_from_model_parallel_region,
        reduce_scatter_model_parallel_region,
        scatter_to_model_parallel_region,
    )

    return {
        "copy_to_model_parallel_region": copy_to_model_parallel_region,
        "gather_from_model_parallel_region": gather_from_model_parallel_region,
        "gather_copy_model_parallel_region": gather_copy_model_parallel_region,
        "reduce_from_model_parallel_region": reduce_from_model_parallel_region,
        "reduce_scatter_model_parallel_region": reduce_scatter_model_parallel_region,
        "scatter_to_model_parallel_region": scatter_to_model_parallel_region,
    }


class LoRALayer(nn.Module):
    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        assert rank > 0
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_dropout_p = float(dropout)
        self.lora_disabled = False
        self.lora_mask: Optional[torch.Tensor] = None
        self.lora_active_indices: Optional[torch.Tensor] = None
        self.lora_module_id = 0
        self._tp_dropout_seed: Optional[int] = None
        self._tp_dropout_call_index = 0

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base_layer, "bias", None)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            modules = self.__dict__.get("_modules", {})
            base_layer = modules.get("base_layer")
            if base_layer is not None and hasattr(base_layer, name):
                return getattr(base_layer, name)
            raise exc

    def _init_lora_parameters(self, in_features: int, out_features: int) -> None:
        weight = self.base_layer.weight
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_features, device=weight.device, dtype=weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_features, self.rank, device=weight.device, dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def _apply_lora_dropout(
        self,
        x: torch.Tensor,
        *,
        tp_consistent: bool,
    ) -> torch.Tensor:
        if not self.training or self.lora_dropout_p == 0.0:
            return x

        world_size, _ = _model_parallel_state()
        if not tp_consistent:
            return memory_efficient_dropout(
                x,
                self.lora_dropout_p,
                self.training,
            )

        if self._tp_dropout_seed is None:
            if world_size == 1:
                return memory_efficient_dropout(
                    x,
                    self.lora_dropout_p,
                    self.training,
                )
            raise RuntimeError(
                "Column LoRA dropout with model_parallel_size > 1 requires "
                "a TP-shared dropout seed context."
            )

        call_index = self._tp_dropout_call_index
        self._tp_dropout_call_index += 1
        seed = derive_lora_dropout_seed(
            self._tp_dropout_seed,
            self.lora_module_id,
            call_index,
        )
        generator = torch.Generator(device=x.device)
        generator.manual_seed(seed)
        return memory_efficient_dropout_with_rng_state(
            x,
            self.lora_dropout_p,
            self.training,
            generator.get_state(),
        )

    def _lora_forward(
        self,
        x: torch.Tensor,
        *,
        sum_lora_a_grad: bool = False,
        sum_lora_b_grad: bool = False,
        tp_consistent_dropout: bool = False,
    ) -> torch.Tensor:
        x = self._apply_lora_dropout(
            x,
            tp_consistent=tp_consistent_dropout,
        )
        lora_a = _sum_model_parallel_gradient(self.lora_a) if sum_lora_a_grad else self.lora_a
        lora_b = _sum_model_parallel_gradient(self.lora_b) if sum_lora_b_grad else self.lora_b
        return F.linear(F.linear(x, lora_a), lora_b) * self.scaling

    def _apply_lora_mask(self, lora_out: torch.Tensor) -> torch.Tensor:
        if self.lora_mask is None:
            return lora_out
        mask = self.lora_mask.to(device=lora_out.device, dtype=lora_out.dtype)
        while mask.ndim < lora_out.ndim:
            mask = mask.unsqueeze(-1)
        return lora_out * mask

    def extra_repr(self) -> str:
        return (
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling}, "
            f"dropout={self.lora_dropout_p}"
        )


class LoRALinear(LoRALayer):
    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        self._init_lora_parameters(base_layer.in_features, base_layer.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.base_layer(x)
        if self.lora_disabled:
            return output
        return output + self._apply_lora_mask(self._lora_forward(x))


class LoRAColumnParallelLinear(LoRALayer):
    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        self._init_lora_parameters(base_layer.in_features, base_layer.output_size_per_partition)
        mark_tensor_parallel_replicated(self.lora_a)
        _broadcast_model_parallel_parameter(self.lora_a)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        ops = _model_parallel_ops()
        if self.base_layer.input_is_parallel:
            if self.base_layer.disable_input_reduce:
                input_parallel = ops["gather_from_model_parallel_region"](input_)
            else:
                input_parallel = ops["gather_copy_model_parallel_region"](input_)
        else:
            if self.base_layer.disable_input_reduce:
                input_parallel = input_
            else:
                input_parallel = ops["copy_to_model_parallel_region"](input_)

        output_parallel = F.linear(input_parallel, self.weight, self.bias)
        if not self.lora_disabled:
            lora_out = self._lora_forward(
                input_parallel,
                sum_lora_a_grad=True,
                tp_consistent_dropout=True,
            )
            output_parallel = output_parallel + self._apply_lora_mask(lora_out)
        if self.base_layer.gather_output:
            return ops["gather_from_model_parallel_region"](output_parallel)
        return output_parallel


class LoRARowParallelLinear(LoRALayer):
    def __init__(self, base_layer: nn.Module, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        self._init_lora_parameters(base_layer.input_size_per_partition, base_layer.out_features)
        mark_tensor_parallel_replicated(self.lora_b)
        _broadcast_model_parallel_parameter(self.lora_b)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        ops = _model_parallel_ops()
        if self.base_layer.input_is_parallel:
            input_parallel = input_
        else:
            input_parallel = ops["scatter_to_model_parallel_region"](input_)

        output_parallel = F.linear(input_parallel, self.weight)
        if not self.lora_disabled:
            lora_out = self._lora_forward(input_parallel, sum_lora_b_grad=True)
            output_parallel = output_parallel + self._apply_lora_mask(lora_out)
        if self.base_layer.parallel_output:
            output = ops["reduce_scatter_model_parallel_region"](output_parallel)
        else:
            output = ops["reduce_from_model_parallel_region"](output_parallel)

        if self.bias is not None:
            output = output + self.bias
        return output


def lora_enabled(rank: int) -> bool:
    return rank > 0


@contextmanager
def disable_lora(model: nn.Module):
    lora_layers = [module for module in model.modules() if isinstance(module, LoRALayer)]
    previous = [layer.lora_disabled for layer in lora_layers]
    try:
        for layer in lora_layers:
            layer.lora_disabled = True
        yield
    finally:
        for layer, was_disabled in zip(lora_layers, previous):
            layer.lora_disabled = was_disabled


@contextmanager
def lora_mask(
    model: nn.Module,
    mask: Optional[torch.Tensor],
    active_indices: Optional[torch.Tensor] = None,
):
    if mask is None:
        yield
        return
    lora_layers = [module for module in model.modules() if isinstance(module, LoRALayer)]
    previous = [
        (layer.lora_mask, layer.lora_active_indices) for layer in lora_layers
    ]
    try:
        for layer in lora_layers:
            layer.lora_mask = mask
            layer.lora_active_indices = active_indices
        yield
    finally:
        for layer, (old_mask, old_active_indices) in zip(lora_layers, previous):
            layer.lora_mask = old_mask
            layer.lora_active_indices = old_active_indices


@contextmanager
def lora_dropout_seed(model: nn.Module, seed: Optional[int]):
    if seed is None:
        yield
        return
    lora_layers = [
        module
        for module in model.modules()
        if isinstance(module, LoRAColumnParallelLinear)
        and module.lora_dropout_p > 0.0
    ]
    previous = [
        (layer._tp_dropout_seed, layer._tp_dropout_call_index)
        for layer in lora_layers
    ]
    try:
        for layer in lora_layers:
            layer._tp_dropout_seed = int(seed)
            layer._tp_dropout_call_index = 0
        yield
    finally:
        for layer, (old_seed, old_call_index) in zip(lora_layers, previous):
            layer._tp_dropout_seed = old_seed
            layer._tp_dropout_call_index = old_call_index


@contextmanager
def lora_runtime(
    model: nn.Module,
    *,
    mask: Optional[torch.Tensor] = None,
    active_indices: Optional[torch.Tensor] = None,
    dropout_seed: Optional[int] = None,
):
    with lora_mask(model, mask, active_indices):
        with lora_dropout_seed(model, dropout_seed):
            yield


def synchronize_lora_dropout_seed(
    model: nn.Module,
    device: torch.device,
    seed: Optional[int] = None,
) -> Optional[int]:
    """Return one shared seed per MP group when Column LoRA dropout is active."""
    if not model.training:
        return None
    needs_shared_seed = any(
        isinstance(module, LoRAColumnParallelLinear)
        and module.lora_dropout_p > 0.0
        for module in model.modules()
    )
    if not needs_shared_seed:
        return None

    world_size, group = _model_parallel_state()
    if world_size == 1:
        return seed

    is_leader = torch.distributed.get_rank(group=group) == 0
    if is_leader:
        if seed is None:
            seed_tensor = torch.randint(
                0,
                _POSITIVE_INT64_MASK,
                (),
                dtype=torch.int64,
                device=device,
            )
        else:
            seed_tensor = torch.tensor(
                int(seed) & _POSITIVE_INT64_MASK,
                dtype=torch.int64,
                device=device,
            )
    else:
        seed_tensor = torch.zeros((), dtype=torch.int64, device=device)

    src = torch.distributed.get_global_rank(group, 0)
    torch.distributed.broadcast(seed_tensor, src=src, group=group)
    return int(seed_tensor.item())


def _parse_target_modules(target_modules: str) -> List[str]:
    return [target.strip() for target in target_modules.split(",") if target.strip()]


def _matches_target(name: str, target_modules: Iterable[str]) -> bool:
    leaf_name = name.rsplit(".", 1)[-1]
    for target in target_modules:
        if target == "all_linear":
            return True
        if leaf_name == target or name.endswith(target):
            return True
    return False


def _get_parent_module(root: nn.Module, module_name: str) -> Tuple[nn.Module, str]:
    if "." not in module_name:
        return root, module_name
    parent_name, child_name = module_name.rsplit(".", 1)
    return root.get_submodule(parent_name), child_name


def _make_lora_module(module: nn.Module, rank: int, alpha: float, dropout: float) -> Optional[LoRALayer]:
    if isinstance(module, LoRALayer):
        return None
    if isinstance(module, nn.Linear):
        return LoRALinear(module, rank, alpha, dropout)
    if type(module).__name__ == "ColumnParallelLinear":
        return LoRAColumnParallelLinear(module, rank, alpha, dropout)
    if type(module).__name__ == "RowParallelLinear":
        return LoRARowParallelLinear(module, rank, alpha, dropout)
    return None


def mark_only_lora_as_trainable(model: nn.Module, train_bias: str = "none") -> None:
    if train_bias not in {"none", "all"}:
        raise ValueError(f"Unsupported LoRA bias training mode: {train_bias}")

    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
        elif train_bias == "all" and name.endswith(".bias"):
            param.requires_grad = True


def lora_parameter_summary(model: nn.Module) -> Dict[str, int]:
    total = 0
    trainable = 0
    lora = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
        if "lora_" in name:
            lora += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "lora_params": lora,
    }


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: str,
    freeze_base: bool = True,
    train_bias: str = "none",
) -> Dict[str, object]:
    if not lora_enabled(rank):
        return {
            "enabled": False,
            "replaced_modules": 0,
            **lora_parameter_summary(model),
        }

    targets = _parse_target_modules(target_modules)
    if not targets:
        raise ValueError("LoRA is enabled, but no target modules were specified.")

    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if name == "" or ".base_layer" in name or ".lora_dropout" in name:
            continue
        if not _matches_target(name, targets):
            continue

        lora_module = _make_lora_module(module, rank, alpha, dropout)
        if lora_module is None:
            continue
        lora_module.lora_module_id = len(replaced)
        parent, child_name = _get_parent_module(model, name)
        setattr(parent, child_name, lora_module)
        replaced.append(name)

    if not replaced:
        raise ValueError(f"LoRA targets {targets} did not match any supported linear modules.")

    if freeze_base:
        mark_only_lora_as_trainable(model, train_bias=train_bias)

    summary = lora_parameter_summary(model)
    return {
        "enabled": True,
        "replaced_modules": len(replaced),
        "target_modules": replaced,
        **summary,
    }
