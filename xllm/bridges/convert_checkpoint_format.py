from pathlib import Path
import fire
from torch.distributed.checkpoint.format_utils import(
    dcp_to_torch_save,
    torch_save_to_dcp
)

from xllm.checkpointing import (
    full_model_dir,
    sharded_model_dir
)


def torch_model_path(rank: int) -> str:
    return f"model.tp{rank:02d}.pt"


def convert_format(mode: str, fsdp_dir: Path, torch_dir: Path, rank: int):
    torch_path = torch_dir / torch_model_path(rank)
    if mode == 'fsdp2torch':
        fsdp_path = fsdp_dir / sharded_model_dir(rank)
        dcp_to_torch_save(fsdp_path, torch_path)
    elif mode == 'torch2fsdp':
        fsdp_path = fsdp_dir / full_model_dir(rank)
        torch_save_to_dcp(torch_path, fsdp_path)
    else:
        raise ValueError(f"Unknown conversion mode: {mode}")


def main(mode: str, fsdp_dir: str, torch_dir: str, model_parallel_size: int):
    fsdp_dir = Path(fsdp_dir)
    torch_dir = Path(torch_dir)
    for rank in range(model_parallel_size):
        print(f'Converting model parallel partition {rank}')
        convert_format(mode, fsdp_dir, torch_dir, rank)


if __name__ == "__main__":
    fire.Fire(main)
