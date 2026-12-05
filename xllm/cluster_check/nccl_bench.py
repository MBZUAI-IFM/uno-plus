from dataclasses import dataclass
from logging import getLogger
import socket
import time
from datetime import timedelta
from typing import Tuple, List, Optional

import numpy as np
import torch
from torch import distributed as dist
from torch.distributed import ProcessGroup

from xllm.distributed.slurm import get_world_size, get_global_rank
from xllm.distributed.utils import reduce_scalar
from .utils import AggClusterMetrics


TENSOR_SIZE = int(2**28)  # ~256M elements = 1GB message size in fp32
SMALL_TENSOR_SIZE = int(2**22)  # ~4M
N_REPEAT = 10
logger = getLogger()


@dataclass
class NCCLSubgroupCheck:
    full_alloc_busbw: float
    group_busbw: float
    max_busbw_in_group: float
    min_busbw_in_group: float
    succeed: bool


@torch.no_grad()
def nccl_bench(
    tensor_size: int = TENSOR_SIZE,
    subgroup_size: int = 16,
    n_repeats: int = N_REPEAT,
    full_alloc_bench: bool = True,
) -> Tuple[NCCLSubgroupCheck, AggClusterMetrics]:
    if get_world_size() == 1:
        logger.warning(f"nccl_test: skipping since world_size is 1")
        return (
            NCCLSubgroupCheck(
                succeed=False,
                group_busbw=-1,
                max_busbw_in_group=-1,
                min_busbw_in_group=-1,
                full_alloc_busbw=-1,
            ),
            {},
        )

    if get_world_size() < subgroup_size:
        subgroup_size = get_world_size()
        logger.warning(
            f"nccl_test: setting subgroup size to {subgroup_size} since world_size is {get_world_size()}"
        )

    assert get_world_size() % subgroup_size == 0, (get_world_size(), subgroup_size)
    gpus_by_group: List[List[int]] = (
        np.arange(get_world_size()).reshape((-1, subgroup_size)).tolist()
    )

    if full_alloc_bench:
        alloc_bws, group = measure_bus_bw_on_groups(
            [list(range(get_world_size()))], n_repeats, tensor_size
        )
        logger.info(f"nccl_test: fill alloc: {alloc_bws}")
        full_alloc_busbw = alloc_bws.avg_bus_bw
        dist.destroy_process_group(group)
    else:
        full_alloc_busbw = -1.0

    busbw, my_group = measure_bus_bw_on_groups(gpus_by_group, n_repeats, tensor_size)
    assert isinstance(my_group, ProcessGroup)
    dist.destroy_process_group(my_group)

    res = NCCLSubgroupCheck(
        succeed=True,
        full_alloc_busbw=full_alloc_busbw,
        group_busbw=busbw.avg_bus_bw,
        min_busbw_in_group=busbw.min_bus_bw,
        max_busbw_in_group=busbw.max_bus_bw,
    )
    logger.info(
        f"nccl_test: busbw: {res.group_busbw:.02f}GB/s for host: {socket.gethostname()}"
    )

    under_150 = 1.0 if res.group_busbw < 150 else 0.0
    under_100 = 1.0 if res.group_busbw < 100 else 0.0

    agg = dict(
        avg_full_alloc_busbw=reduce_scalar(full_alloc_busbw, 'mean'),
        min_full_alloc_busbw=reduce_scalar(full_alloc_busbw, 'min'),
        max_full_alloc_busbw=reduce_scalar(full_alloc_busbw, 'max'),
        avg_of_busbw=reduce_scalar(res.group_busbw, 'mean'),
        min_of_busbw=reduce_scalar(res.group_busbw, 'min'),
        max_of_busbw=reduce_scalar(res.group_busbw, 'max'),
        max_of_individual_busbw=reduce_scalar(res.max_busbw_in_group, 'max'),
        min_of_individual_busbw=reduce_scalar(res.min_busbw_in_group, 'min'),
        n_groups_with_busbw_under_100=reduce_scalar(under_100, 'sum') / subgroup_size,
        n_groups_with_busbw_under_150=reduce_scalar(under_150, 'sum') / subgroup_size,
    )

    logger.info(f"nccl_test: agg_metrics: {agg}")

    return res, agg


@dataclass
class BusBW:
    avg_bus_bw: float
    min_bus_bw: float
    max_bus_bw: float


def measure_bus_bw_on_groups(
    gpus_by_group: List[List[int]],
    n_repeats: int = N_REPEAT,
    tensor_size: int = TENSOR_SIZE,
    allow_no_group: bool = False,
    timeout: int = 1800,
) -> Tuple[BusBW, Optional[ProcessGroup]]:
    to_gather = torch.randn(tensor_size, device="cuda", dtype=torch.float)
    my_group: Optional[ProcessGroup] = None
    for gpus in gpus_by_group:
        assert len(gpus) > 0
        group = torch.distributed.new_group(ranks=gpus, timeout=timedelta(timeout))
        if get_global_rank() in gpus:
            assert my_group is None
            my_group = group
    if allow_no_group and my_group is None:
        return BusBW(-1, -1, -1), None
    assert my_group is not None
    all_speeds = []
    # warmup
    subgroup_size = torch.distributed.get_world_size(my_group)
    torch.distributed.all_reduce(to_gather, group=my_group)
    torch.cuda.synchronize()
    for n in range(n_repeats):
        torch.distributed.barrier(group=my_group)
        s = time.time()
        torch.distributed.all_reduce(to_gather, group=my_group)
        torch.cuda.synchronize()
        delta = time.time() - s
        size_b = tensor_size * 4
        speed = size_b / delta / (1024**3)  # GB/s
        all_speeds.append(speed)
    all_busbw = [s * (2 * (subgroup_size - 1) / subgroup_size) for s in all_speeds]

    busbw = np.mean(all_busbw).item()

    bws = []
    for op in [dist.ReduceOp.AVG, dist.ReduceOp.MIN, dist.ReduceOp.MAX]:  # type: ignore
        tmp = torch.tensor(busbw).float().cuda()
        torch.distributed.all_reduce(tmp, op=op, group=my_group)
        bws.append(tmp.item())

    avg_busbw, min_busbw, max_busbw = bws

    return (
        BusBW(avg_bus_bw=avg_busbw, min_bus_bw=min_busbw, max_bus_bw=max_busbw),
        my_group,
    )
