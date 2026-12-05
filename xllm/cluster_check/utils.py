from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Union
import socket
import subprocess
from logging import getLogger

logger = getLogger()

AggClusterMetrics = Dict[str, float]


def _to_str(inp: Optional[Union[bytes, str]]) -> str:
    if inp is None:
        return ""
    elif isinstance(inp, str):
        return inp
    else:
        return str(inp.decode("utf-8"))


@dataclass
class CommandOutput:
    cmd: str
    raw_output: str
    err_msg: Optional[str]
    timed_out: bool
    hostname: str
    at: str

    def succeed(self):
        return self.err_msg is None

    @staticmethod
    def did_not_run(cmd: str):
        # need to create fake results when not running (when only GPU0 run
        # the test to be able to agg metrics across GPUs
        # there is probably a better way?
        return CommandOutput(
            cmd,
            raw_output="",
            err_msg="didn't run (only GPU 0 on host run this cmd)",
            timed_out=False,
            hostname=socket.gethostname(),
            at="unk",
        )


def command(cmd: str, timeout: int, silent: bool = False) -> CommandOutput:
    hostname = socket.gethostname()
    err_msg: Optional[str] = None
    timedout = False
    try:
        logger.info(f"Going to check {cmd!r}...")
        output = subprocess.check_output(
            cmd, shell=True, encoding="utf-8", timeout=timeout, stderr=subprocess.STDOUT
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
        stdout = _to_str(err.output)
        stderr = _to_str(err.stderr)
        err_msg = str(err)
        output = "==== stderr ====\n".join([stdout, stderr])
        if isinstance(err, subprocess.TimeoutExpired):
            timedout = True
            if not silent:
                logger.warning(
                    f"Command {cmd!r} timed-out ({err.timeout}) on host {hostname}: {err}"
                    f" - stdout:...{stdout[-300:]}"
                    f" - -stderr:...{stderr[-100:]}"
                )
        elif not silent:
            logger.warning(
                f"Command {cmd!r} failed on host {hostname}: {err}"
                f" - stdout:...{stdout[-300:]}"
                f" - -stderr:...{stderr[-100:]}"
            )
    else:
        if not silent:
            logger.info(f"Command {cmd!r} succeed on host {hostname}")
    return CommandOutput(
        cmd=cmd,
        raw_output=output,
        err_msg=err_msg,
        timed_out=timedout,
        hostname=hostname,
        at=datetime.now().isoformat(),
    )


def log_cmd_output(log_path: Path, cmd_out: CommandOutput, tag: str):
    with log_path.open("a") as fp:
        fp.write(f"============= START: {tag} ===========\n")
        fp.write(f"{cmd_out.cmd}\n")
        fp.write(f"host: {cmd_out.hostname}\n")
        fp.write(f"at: {cmd_out.at}\n")
        fp.write(f"succeed? {cmd_out.succeed()}\n")
        fp.write(f"=====\n")
        fp.write(f"{cmd_out.raw_output}\n")
        if cmd_out.err_msg:
            fp.write(f"=== ERROR {tag}\n")
            fp.write(f"{cmd_out.err_msg}\n")
        fp.write(f"============= END:{tag} =============\n")
        fp.write("\n" * 2)


def add_to_metrics(all_metrics: Dict[str, Any], new_metrics: Dict[str, Any], tag: str):
    tagged: Dict[str, Any] = {f"{tag}/{k}": v for k, v in new_metrics.items()}
    # test if keys not here ?
    all_metrics.update(tagged)
