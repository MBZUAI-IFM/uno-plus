import os
from logging import getLogger

from xllm.data.tokenizer import Tokenizer
from xllm.eval.task.base import BaseTask
from xllm.eval.task.nq import NQTask
from xllm.eval.task.tqa import TQATask
from xllm.eval.task.boolq import BoolQTask
from xllm.eval.task.piqa import PIQATask
from xllm.eval.task.siqa import SIQATask
from xllm.eval.task.hellaswag import HellaSwagTask
from xllm.eval.task.winogrande import WinoGrandeTask
from xllm.eval.task.copa import COPATask
from xllm.eval.task.obqa import OBQATask
from xllm.eval.task.arc import ARCTask
from xllm.eval.task.race import RACETask

from xllm.eval.task.math import MATHTask, MATHMiniTask, AIMETask, AIME24Task, AIME25Task, AIME26Task
from xllm.eval.task.gsm8k import GSM8KTask
from xllm.eval.task.mmlu import MMLUTask
import re
from typing import Tuple
from xllm.eval.task.rtp import RTPTask
from xllm.eval.task.truthfulqa import TruthfulQATask

from xllm.eval.task.lost_in_middle import KVRetrievalTask
from xllm.eval.task.get_1st_sent import Get1stSentenceTask
from xllm.eval.task.scrolls import (
    GovReport,
    NarrativeQA,
    Qasper,
    QMSum,
    QuALITY,
    SummScreenFD,
)
from xllm.eval.task.needle_in_haystack import NeedleInHaystack
from xllm.eval.task.ruler import (
    RulerNIAH,
    RulerVT,
    RulerCWE,
    RulerFWE,
    RulerQA,
)
from xllm.eval.task.longbench_v2 import LongBenchV2Task
from xllm.eval.task.arabic_mmlu import ArabicMMLUTask

from xllm.eval.task.gpqa import GPQATask
from xllm.eval.task.mmlu_pro_cot import MMLUProCoTTask
from xllm.eval.task.mmlu_pro import MMLUProTask
from xllm.eval.task.bbh_cot import BBHCoTTask
from xllm.eval.task.bbh import BBHTask
from xllm.eval.task.drop import DROPTask

logger = getLogger()
try:
    from xllm.eval.task.human_eval import HumanEvalTask
except Exception as e:
    logger.warning(f"Error importing HumanEvalTask. {type(e)}: {e}")

try:
    from xllm.eval.task.mbpp import MBPPTask
except Exception as e:
    logger.warning(f"Error importing MBPP. {type(e)}: {e}")


def get_task(
    tasks_root_dir: str, task_name: str, tokenizer: Tokenizer
) -> Tuple[str, BaseTask]:

    is_special_math = task_name.startswith("math_") or task_name.startswith(
        "math-mini_"
    )
    is_special_code = task_name.startswith("human_eval_") or task_name.startswith(
        "mbpp_"
    )
    if is_special_math:
        assert re.match(r"(math|math-mini)_k=\d_rfs=(0|1)", task_name) is not None
        task_name, majority_voting_str, random_fewshots_str = task_name.split("_")
        majority_voting = int(majority_voting_str.split("=")[-1])
        assert majority_voting > 0
        random_fewshots = bool(random_fewshots_str.split("=")[-1])

    if is_special_code:
        assert re.match(r"(human_eval|mbpp)_k=\d", task_name) is not None
        task_name, pass_at_k_str = task_name.split("_k")
        pass_at_k = int(pass_at_k_str.split("=")[-1])
        assert pass_at_k > 0

    if task_name not in BaseTask.tasks:
        raise ValueError(f"Unknown task: {task_name}")
    task_cls = BaseTask.tasks[task_name]
    task_dir = os.path.join(tasks_root_dir, task_name)
    task = task_cls(tokenizer, task_dir)
    if is_special_math:
        assert isinstance(task, MATHTask)
        task.majority_voting_k = majority_voting
        task.random_fewshots = random_fewshots
    if is_special_code:
        assert isinstance(task, (HumanEvalTask, MBPPTask))
        task.pass_at_k = pass_at_k
    return task_name, task
