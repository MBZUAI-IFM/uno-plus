from dataclasses import dataclass
import logging
import re
from collections import defaultdict
from typing import Tuple, List, Dict

from .utils import command, CommandOutput, AggClusterMetrics
from xllm.distributed.utils import reduce_scalar

IGNORE_XIDS = {43}
EXIT_XIDS = {74}


@dataclass
class XidOut:
    succeed: bool
    n_xids: int
    n_important_xids: int
    n_xids_to_exit: int
    xids: List[Tuple[int, int]]


XID_REGEX = re.compile(r"Xid\s*\(.*?\):\s*(?P<xid>\d+)")


def parse_output(res: CommandOutput) -> XidOut:
    n_xids = 0
    n_important_xids = 0
    n_xids_to_exit = 0
    xids: Dict[int, int] = defaultdict(int)
    lines = [l for l in res.raw_output.splitlines() if "Xid" in l]
    res.raw_output = "\n".join(lines)
    if res.succeed():
        n_xids = len(lines)
        for match in XID_REGEX.finditer(res.raw_output):
            xid = int(match.groupdict()["xid"])
            xids[xid] += 1
            if xid not in IGNORE_XIDS:
                n_important_xids += 1
            if xid in EXIT_XIDS:
                n_xids_to_exit += 1

    return XidOut(
        succeed=res.succeed(),
        n_xids=n_xids,
        xids=list(xids.items()),
        n_xids_to_exit=n_xids_to_exit,
        n_important_xids=n_important_xids,
    )


def check_xid(should_run: bool) -> Tuple[XidOut, CommandOutput, AggClusterMetrics]:
    cmd = "/bin/dmesg -T"
    if should_run:
        cmd_out = command(cmd, timeout=5)
    else:
        cmd_out = CommandOutput.did_not_run(cmd)
    res = parse_output(cmd_out)
    if res.n_important_xids > 0:
        logging.warning(
            f"Xids detected on host: {cmd_out.hostname}: {res.n_important_xids} - {res.xids}"
        )
    elif res.n_xids_to_exit > 0:
        logging.warning(
            f"Bad xids detected on host, we should probably exit: {cmd_out.hostname}: {res.n_xids_to_exit} - {res.xids}"
        )
    else:
        logging.info(f"No Xids detected on host: {cmd_out.hostname}")

    agg = {
        "n_hosts_with_xids_to_exit": reduce_scalar(int(res.n_xids_to_exit > 0), 'sum'),
        "n_hosts_with_xids": reduce_scalar(int(res.n_important_xids > 0), 'sum'),
        "n_xids_sum": reduce_scalar(res.n_important_xids, 'sum'),
    }

    return res, cmd_out, agg


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(check_xid(should_run=True))
