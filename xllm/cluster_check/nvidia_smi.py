import logging
import re
from dataclasses import dataclass
from typing import Tuple

from .utils import command, CommandOutput, AggClusterMetrics
from xllm.distributed.utils import reduce_scalar

logger = logging.getLogger()


regex = re.compile(r"(DRAM|SRAM) (Correctable|Uncorrectable)\s+\:\s(?P<error>\d+)")


@dataclass
class EccErrorsOut:
    succeed: bool
    ecc_errors: int


def parse_nvidia_smi_q(cmd_out: CommandOutput, warning_threshold: int) -> EccErrorsOut:
    succeed = cmd_out.succeed()
    error_count = 0
    if succeed:
        for match in regex.finditer(cmd_out.raw_output):
            this_error_count = int(match.groupdict()["error"])
            # Sometimes it's reported as UINT64_MAX, which later causes overflow.
            # https://fb.workplace.com/groups/3806824396103072/posts/5765106760274816
            if this_error_count == 2**64 - 1:
                logger.warning(
                    f"Unbelievably high ECC Errors found for host {cmd_out.hostname}, capping at {warning_threshold}"
                )
                this_error_count = warning_threshold
            error_count += this_error_count

    return EccErrorsOut(succeed=succeed, ecc_errors=error_count)


def check_nvidia_smi_q(
    should_run: bool,
    warning_threshold: int = 100_000,
) -> Tuple[EccErrorsOut, CommandOutput, AggClusterMetrics]:
    cmd = "nvidia-smi -q"
    if should_run:
        cmd_out = command(cmd=cmd, timeout=20)
    else:
        cmd_out = CommandOutput.did_not_run(cmd)

    res = parse_nvidia_smi_q(cmd_out, warning_threshold)

    if res.ecc_errors > warning_threshold:
        logger.warning(
            f"High aggregated ECC Errors found for host: {cmd_out.hostname} - sum: {res.ecc_errors}"
        )
    else:
        logger.info(
            f"Aggregated ECC Errors found for host: {cmd_out.hostname} - sum: {res.ecc_errors}"
        )

    return res, cmd_out, agg_ecc_errors_across_gpus(res, warning_threshold)


def agg_ecc_errors_across_gpus(
    res: EccErrorsOut,
    warning_threshold: int
) -> AggClusterMetrics:
    return {
        "n_hosts_with_high_error_count": reduce_scalar(
            int(res.ecc_errors > warning_threshold),
            op='sum'
        ),
        "n_errors_sum": reduce_scalar(res.ecc_errors, op='sum'),
    }
