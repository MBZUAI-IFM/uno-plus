from typing import Dict, List
import re

from xllm.data.tokenizer import Tokenizer
from xllm.eval.task.base import BaseTask, Example, GenerationTask
from xllm.eval.utils import classproperty, custom_rouge_score


MAX_LEN = 128000


class Get1stSentenceTask(GenerationTask):
    dataset_dirs = ["get_1st_sent/"]
    metrics = ["rouge3", "rougeL"]
    eval_file = "test.jsonl"
    max_text_len: int = MAX_LEN
    max_gen_len: int = 256
    max_prompt_len: int = MAX_LEN

    sep = "\n\n"
    fewshot_mode: str = "random"
    n_fewshot: int = 0

    def __init__(self, tokenizer: Tokenizer, task_dir: str):
        super(Get1stSentenceTask, self).__init__(tokenizer=tokenizer, task_dir=task_dir)

    @classproperty
    def get_kth_sentence_tasks(
        cls,
    ) -> Dict[str, "Get1stSentenceTask"]:
        tasks = {
            k: v
            for k, v in BaseTask.tasks.items()
            if k.startswith("get_1st_sent/") and v is not Get1stSentenceTask
        }
        return tasks  # type: ignore

    def textify_example(self, example: Example) -> str:
        input_str = example["input"]
        target_str = self.get_target(example)
        return f"{input_str}\n\n{self.get_question(example)}{target_str}"

    def get_question(self, example: Example) -> str:
        return example["question"]

    def get_prompt(self, example: Example) -> str:
        input_str = example["input"]
        return f"{input_str}\n\n{self.get_question(example)}"

    def get_target(self, example: Example) -> str:
        target = f"{example['target']}"
        return target

    def extract_result(self, prediction):
        return prediction

    def evaluate(self, prediction, example):
        ground_truth = self.get_target(example).strip()

        match = re.search(r"\(\d+\)", prediction)
        if match:
            prediction = prediction[: match.start()]
        prediction = prediction.split("\n")[0].strip()
        rouge_metric = custom_rouge_score(prediction, ground_truth)
        metrics = {"rouge3": rouge_metric["rouge3"], "rougeL": rouge_metric["rougeL"]}
        return metrics

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        return generation


LONGER_CONTEXT_RETRIEVE_Kth_SENTENCE_TASKS_NAMES = [
    "256_books",
    "1024_books",
    "2048_books",
    "4096_books",
    "8192_books",
    # "10240_books",
    # "12288_books",
    # "14336_books",
    "16384_books",
    # "20480_books",
    # "24576_books",
    # "28672_books",
    "32000_books",  # leave some spaces for 32k task
    # # "32768_books",
    # "48000_books",
    "80000_books",
    # "64000_books",
    "100000_books",
    # "120000_books",
]

for task_name in LONGER_CONTEXT_RETRIEVE_Kth_SENTENCE_TASKS_NAMES:
    cap_task_name = "".join([s.capitalize() for s in task_name.split("_")])
    task_cls = type(
        cap_task_name,
        (Get1stSentenceTask,),
        {"dataset_dirs": [f"get_1st_sent/{task_name}"]},
    )
