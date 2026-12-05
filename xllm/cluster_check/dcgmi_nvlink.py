from dataclasses import dataclass
import logging
import re
from collections import defaultdict
from typing import Tuple, List, Dict

from .utils import CommandOutput, command, AggClusterMetrics
from xllm.distributed.utils import reduce_scalar

logger = logging.getLogger()

REGEX = re.compile(r"->\s(?P<type>.*?)\s*\|\s*(?P<n_err>\d+)\s*\|\n")


@dataclass
class NVLinkErrorOut:
    succeed_count: int
    n_nvlink_errors: int
    n_recovery_nvlink_errors: int
    nvlinks_errors: List[Tuple[str, int]]


def check_nvlink_error_counters(
    n_gpus: int,
    should_run: bool,
    warning_threshold=1_000_000,
) -> Tuple[NVLinkErrorOut, List[CommandOutput], AggClusterMetrics]:
    outs = []
    all_res = []
    for gpu_id in range(n_gpus):
        cmd = f"dcgmi nvlink -e -g {gpu_id}"
        if should_run:
            cmd_out = command(cmd, timeout=10)
        else:
            cmd_out = CommandOutput.did_not_run(cmd)
        res = parse_dcgmi(cmd_out)
        outs.append(cmd_out)
        all_res.append(res)

    res = agg_res(all_res)

    if res.n_nvlink_errors > warning_threshold:
        logger.warning(
            f"High aggregated nvlink errors counts found for host: {outs[0].hostname} - sum: {res.n_nvlink_errors}"
        )
    else:
        logger.info(
            f"Aggregated nvlink errors counts found for host: {outs[0].hostname} - sum: {res.n_nvlink_errors}"
        )
    return res, outs, agg_nvlink_errors_across_gpus(res, warning_threshold)


def agg_nvlink_errors_across_gpus(
    res: NVLinkErrorOut, warning_threshold: int
) -> AggClusterMetrics:
    return {
        "n_hosts_with_high_error_count": reduce_scalar(
            int(res.n_nvlink_errors > warning_threshold),
            op='sum'
        ),
        "n_errors_sum": reduce_scalar(res.n_nvlink_errors, op='sum'),
        "n_recovery_nvlink_errors_sum": reduce_scalar(res.n_recovery_nvlink_errors, op='sum'),
    }


def parse_dcgmi(cmd_out: CommandOutput) -> NVLinkErrorOut:
    succeed = cmd_out.succeed()
    errors: Dict = defaultdict(int)
    if succeed:
        for match in REGEX.finditer(cmd_out.raw_output):
            gdict = match.groupdict()
            errors[gdict["type"].strip()] += int(gdict["n_err"].strip())
    return NVLinkErrorOut(
        succeed_count=int(succeed),
        nvlinks_errors=list(errors.items()),
        n_recovery_nvlink_errors=int(errors.get("Recovery Error", 0)),
        n_nvlink_errors=sum(errors.values()),
    )


def agg_res(all_res: List[NVLinkErrorOut]) -> NVLinkErrorOut:
    agg_res = NVLinkErrorOut(
        succeed_count=0,
        n_nvlink_errors=0,
        n_recovery_nvlink_errors=0,
        nvlinks_errors=[],
    )
    nvlinks_errors: Dict[str, int] = defaultdict(int)
    for res in all_res:
        agg_res.succeed_count += res.succeed_count
        agg_res.n_nvlink_errors += res.n_nvlink_errors
        agg_res.n_recovery_nvlink_errors += res.n_recovery_nvlink_errors
        for k, v in res.nvlinks_errors:
            nvlinks_errors[k] += v
    agg_res.nvlinks_errors.extend(nvlinks_errors.items())
    return agg_res
