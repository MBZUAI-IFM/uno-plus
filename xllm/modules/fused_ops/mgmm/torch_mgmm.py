from itertools import accumulate
from typing import List, Union

import torch


def group_offsets(group_sizes: Union[List[int], torch.Tensor], device: torch.device) -> torch.Tensor:
    """int32 end offsets on ``device`` for torch._grouped_mm.

    A tensor is taken as offsets already (device-side, no host round trip). A list
    of sizes is turned into offsets on the host and copied from pinned memory
    without blocking the host.
    """
    if isinstance(group_sizes, torch.Tensor):
        if group_sizes.dtype != torch.int32:
            raise TypeError("grouped-mm offsets must be int32")
        return group_sizes
    host = torch.tensor(list(accumulate(group_sizes)), dtype=torch.int32, pin_memory=True)
    return host.to(device, non_blocking=True)


def _torch_multi_group_matmul(inp1, inp2, inp3, group_sizes, transpose: bool):
    n_bsz, d1, d2 = inp2.shape
    if not isinstance(group_sizes, torch.Tensor):
        assert len(group_sizes) == n_bsz
    else:
        assert group_sizes.numel() == n_bsz
    offsets = group_offsets(group_sizes, inp1.device)

    out = torch._grouped_mm(inp1, inp2.transpose(1, 2) if transpose else inp2, offs=offsets)
    if inp3 is None:
        return out, None

    if transpose:
        out2 = torch._grouped_mm(inp3.transpose(0, 1), inp1, offs=offsets)
    else:
        out2 = torch._grouped_mm(inp1.transpose(0, 1), inp3, offs=offsets)

    return out, out2
