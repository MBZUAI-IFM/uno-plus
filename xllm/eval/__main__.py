"""Native xLLM checkpoint evaluation.

    torchrun --nproc_per_node=<N> -m xllm.eval --checkpoint_dir=<dcp dir> --dump_dir=<out> ...

Run it as a module, not as ``python xllm/eval/main.py``: as a script, Python puts
``xllm/eval/`` first on ``sys.path``, and ``import xllm`` then depends on the
package being installed.
"""

from xllm.configuration import cfg_from_cli
from xllm.eval.main import EvalConf, main

if __name__ == "__main__":
    cfg: EvalConf = cfg_from_cli(schema=EvalConf)
    main(cfg)
