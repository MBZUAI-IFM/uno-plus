from typing import Dict, Tuple, List
import time
from dataclasses import dataclass, asdict
import logging
import pynvml
import traceback
import math

import torch
import torch.distributed as dist
from xllm.utils import aggregate_dict

logger = logging.getLogger()


@dataclass
class Timings:
    starting: float = 0.0
    data_loading: float = 0.0
    forward_backward: float = 0.0
    gradient_clipping: float = 0.0
    grad_stats: float = 0.0
    optimize: float = 0.0
    logging: float = 0.0
    checkpointing: float = 0.0
    eval: float = 0.0
    gpu_check: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def load_state_dict(self, state_dict):
        # backward compatible
        missing_keys = []
        new_state = asdict(self)
        keys = list(new_state.keys())
        for key in keys:
            if key in state_dict:
                setattr(self, key, state_dict.pop(key))
            else:
                missing_keys.append(key)

        additional_keys = list(state_dict.keys())

        if len(missing_keys) > 0:
            logger.warning(f"Missing keys when reloading Timings: {missing_keys}")
        if len(additional_keys) > 0:
            logger.warning(f"Additional keys when reloading Timings: {missing_keys}")

        logger.info(f"Reloaded timings: {asdict(self)}")

    def get_stats(self) -> Dict[str, float]:
        dict_ = self.to_dict()
        total = sum(dict_.values())
        stats = {}
        for key, value in dict_.items():
            # cum ratio before for tb filtering
            stats[f"cum/{key}"] = float(value)
            stats[f"ratio/{key}"] = float(value) / total
        return stats


class GPUMonitor:
    def __init__(self):
        pynvml.nvmlInit()
        self.device = torch.cuda.current_device()
        assert self.device >= 0
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device)
        self.disable_nvml = False

    def _collect_nvml_stats(self) -> Tuple[float, float, float, float]:
        utilization, memory_used, temperature, power = -1, -1, -1, -1

        if self.disable_nvml:
            logger.warning(
                "NVML stats collection is disabled due to previous failure and will not be retried."
            )
            return utilization, memory_used, temperature, power

        try:
            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
            memory_used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 1024**3
            temperature = pynvml.nvmlDeviceGetTemperature(
                self.handle, sensor=pynvml.NVML_TEMPERATURE_GPU
            )
            power = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000
        except Exception as e:
            self.disable_nvml = True
            logger.error(
                "NVML stats collection failed with the exception and will not be retried later. "
                "Stats are filled with -1 from now on. Exception below."
            )
            logger.error(traceback.format_exc())
        return utilization, memory_used, temperature, power

    def get_stats(self) -> Dict[str, float]:
        """
        https://docs.nvidia.com/deploy/nvml-api/structnvmlUtilization__t.html#structnvmlUtilization__t
        https://docs.nvidia.com/deploy/nvml-api/structnvmlMemory__t.html#structnvmlMemory__t
        """
        utilization, memory_used, temperature, power = self._collect_nvml_stats()

        mem_stats = torch.cuda.memory_stats()
        gpu_stats = {
            "gpu_usage": utilization,
            "used_memory_gb": memory_used,
            "power": power,
            "temperature": temperature,
            "active_gb": mem_stats["active_bytes.all.peak"] / 1024**3,
            "allocated_gb": mem_stats["allocated_bytes.all.peak"] / 1024**3,
            "reserved_gb": mem_stats["reserved_bytes.all.peak"] / 1024**3,
            "num_alloc_retries": mem_stats["num_alloc_retries"],
        }
        return gpu_stats

    @staticmethod
    def aggregate_gpu_info(gpu_info):
        return {f"gpus/{k}": v for k, v in aggregate_dict(gpu_info).items()}


class LossTracker:
    def __init__(self, src_names: List[str]):
        self.src_names = sorted(src_names)
        self.losses: Dict[str, List[float]] = {name: [] for name in self.src_names}

    def update(self, srcs: List[str], losses: List[float]):
        assert len(srcs) == len(losses)
        for name, loss in zip(srcs, losses):
            self.losses[name].append(loss)

    def stats(self, reset: bool) -> Dict[str, float]:
        start = time.time()

        # sum / min / max / counts
        min_losses = [min(self.losses[x], default=math.inf) for x in self.src_names]
        max_losses = [max(self.losses[x], default=0) for x in self.src_names]
        sum_losses = [sum(self.losses[x]) for x in self.src_names]
        counts = [len(self.losses[x]) for x in self.src_names]

        # aggregate min / max
        min_tensor = torch.tensor(min_losses, dtype=torch.float64).cuda()
        max_tensor = torch.tensor(max_losses, dtype=torch.float64).cuda()
        dist.all_reduce(min_tensor, op=dist.ReduceOp.MIN)
        dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)

        # aggregate sum and count
        tensor = torch.tensor([sum_losses, counts], dtype=torch.float64).cuda()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

        # aggregate all stats
        min_ = min_tensor.tolist()
        max_ = max_tensor.tolist()
        mean_ = (tensor[0] / torch.clamp(tensor[1], min=1)).tolist()
        stats: Dict[str, float] = {}
        for i, name in enumerate(self.src_names):
            stats[f"mean__{name}"] = mean_[i]
            stats[f"min__{name}"] = min_[i]
            stats[f"max__{name}"] = max_[i]

        # reset stats
        if reset:
            self.losses = {name: [] for name in self.src_names}

        stats["time"] = time.time() - start
        return stats
