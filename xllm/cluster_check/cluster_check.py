import json
import os
import socket
import torch
from dataclasses import asdict
from datetime import datetime
from logging import getLogger
from pathlib import Path

from .xids import check_xid
from .nccl_bench import nccl_bench
from .dcgmi_nvlink import check_nvlink_error_counters
from .nvidia_smi import check_nvidia_smi_q
from .utils import AggClusterMetrics, add_to_metrics, log_cmd_output
from xllm.utils import get_n_restarts, mkdir

logger = getLogger()

N_GPUS = 8


def check_cluster(
    global_rank: int,
    dump_dir: Path,
    check_level: int,
    step: int
) -> AggClusterMetrics:
    logger.info("Starting cluster checks...")

    is_gpu0 = global_rank % N_GPUS == 0
    log_dir = dump_dir / "cluster_checks"

    log_path = log_dir / "logs" / f"worker_{global_rank:04d}.txt"
    jsonl_log_path = log_dir / "jsonl" / f"worker_{global_rank:04d}.jsonl"
    mkdir([log_path.parent, jsonl_log_path.parent], global_rank == 0, exist_ok=True)

    n_restarts = get_n_restarts(dump_dir=dump_dir, rank=global_rank)
    all_metrics = {
        "at": datetime.now().isoformat(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "step": step,
        "job_id": os.environ.get("SLURM_JOB_ID", 0),
        "restart": os.environ.get("SLURM_RESTART_COUNT", 0),
        "n_restart": n_restarts,
    }

    tb_agg_metrics: AggClusterMetrics = {"n_restart": float(n_restarts)}

    # should always trigger
    if check_level >= 0:
        xids, xids_cmd_out, agg_xids = check_xid(should_run=is_gpu0)
        add_to_metrics(all_metrics, asdict(xids), "xids")
        log_cmd_output(log_path, xids_cmd_out, "xids")
        add_to_metrics(tb_agg_metrics, agg_xids, "xids")

    if check_level >= 1:
        nccl_pair_bench_res, agg_nccl = nccl_bench()
        add_to_metrics(all_metrics, asdict(nccl_pair_bench_res), "nccl_bench")
        add_to_metrics(tb_agg_metrics, agg_nccl, "nccl_bench")

    if check_level >= 2:
        nvlink_errors, dcgmi_cmd_outs, agg_nvlink_errors = check_nvlink_error_counters(
            n_gpus=N_GPUS, warning_threshold=1_000_000, should_run=is_gpu0
        )
        add_to_metrics(all_metrics, asdict(nvlink_errors), "nvlink_errors")
        add_to_metrics(tb_agg_metrics, agg_nvlink_errors, "nvlink_errors")
        for dcgmi_cmd_out in dcgmi_cmd_outs:
            log_cmd_output(log_path, dcgmi_cmd_out, "nvlink_errors")

        ecc_errors, nvidida_cmd_out, agg_ecc_errors = check_nvidia_smi_q(
            warning_threshold=100_000, should_run=is_gpu0
        )
        add_to_metrics(all_metrics, asdict(ecc_errors), "ecc_errors")
        add_to_metrics(tb_agg_metrics, agg_ecc_errors, "ecc_errors")
        log_cmd_output(log_path, nvidida_cmd_out, "ecc_errors")

    with jsonl_log_path.open("a") as fp:
        fp.write(f"{json.dumps(all_metrics)}\n")

    logger.info(f"Done with cluster checks (logged at: {log_path})")

    # NCCL checks seem to push reserved memory a lot. Good to clear cache after it
    torch.cuda.empty_cache()
    return tb_agg_metrics
