from torch import nn


_TENSOR_PARALLEL_REPLICATED_ATTR = "_xllm_tensor_parallel_replicated"


def mark_tensor_parallel_replicated(parameter: nn.Parameter) -> None:
    """Mark a parameter as one logical value replicated across TP ranks."""
    setattr(parameter, _TENSOR_PARALLEL_REPLICATED_ATTR, True)


def is_tensor_parallel_replicated(parameter: nn.Parameter) -> bool:
    """Return whether a parameter is replicated across its TP group."""
    return bool(getattr(parameter, _TENSOR_PARALLEL_REPLICATED_ATTR, False))
