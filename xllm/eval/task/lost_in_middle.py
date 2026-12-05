from typing import Dict, List, Type, Tuple
import json

from xllm.data.tokenizer import Tokenizer
from xllm.eval.task.base import BaseTask, Example, GenerationTask
from xllm.eval.utils import classproperty
from copy import deepcopy
import os

MAX_LEN = 100000


def get_kv_retrieval_prompt(
    data: List[Tuple[str, str]],
    key: str,
):
    if not data:
        raise ValueError(f"Provided `data` must be truthy, got: {data}")
    if not key:
        raise ValueError(f"Provided `key` must be truthy, got: {key}")
    if key not in [x[0] for x in data]:
        raise ValueError(f"Did not find provided `key` {key} in data {data}")
    if len(data) != len(set([x[0] for x in data])):
        raise ValueError(f"`data` has duplicate keys: {data}")
    if len(data) < 2:
        raise ValueError(f"Must have at least 2 items in data: {data}")

    prompt_template = (
        # "Extract the value corresponding to the specified key in the JSON object below.\n"
        # "JSON data:\n"
        "{formatted_kv_records}\n"
        "IMPORTANT KEY {key}, Value:"
        # 'Key: "{key}"'
        # ":"
        # "Corresponding value:"
    )

    # Format the KV data into a string
    formatted_kv_records = ""
    for index, record in enumerate(data):
        # start_character = "{" if index == 0 else " "
        # data_string = f'"{record[0]}": "{record[1]}"'
        # end_character = ",\n" if index != len(data) - 1 else "}"
        # end_character = ";\n" if index != len(data) - 1 else "}"

        if record[0] == key:
            data_string = f"IMPORTANT KEY {record[0]}, Value: {record[1]}"
        else:
            data_string = f"{record[0]}, {record[1]}"

        start_character = "RECORD START\n" if index == 0 else " "
        end_character = ";\n" if index != len(data) - 1 else "\nRECORD END"

        formatted_kv_records += start_character + data_string + end_character

    return prompt_template.format(formatted_kv_records=formatted_kv_records, key=key)


def build_task_file(fin: str, gold_index: int):

    samples = []
    with open(fin) as f:
        for l in f:
            input_example = json.loads(l)
            ordered_kv_records = deepcopy(input_example["ordered_kv_records"])

            key = input_example["key"]
            value = input_example["value"]
            original_kv_index = ordered_kv_records.index([key, value])
            original_kv = ordered_kv_records.pop(original_kv_index)
            ordered_kv_records.insert(gold_index, original_kv)

            kv_prompt = get_kv_retrieval_prompt(data=ordered_kv_records, key=key)
            samples.append({
                "input": kv_prompt,
                "groundtruth": value
            })

    task_dir = os.path.dirname(fin)

    os.makedirs(f'{task_dir}/{gold_index}', exist_ok=True)
    with open(f'{task_dir}/{gold_index}/test.jsonl', 'w') as g:
        for s in samples:
            g.write(json.dumps(s) + "\n")


class KVRetrievalTask(GenerationTask):
    dataset_dirs = ["lost_in_middle/kv_retrieval"]
    metrics = ["accuracy"]
    eval_file = "test.jsonl"
    max_text_len: int = MAX_LEN
    max_gen_len: int = 256
    max_prompt_len: int = MAX_LEN

    sep = "\n\n"
    fewshot_mode: str = "random"
    n_fewshot: int = 0

    def __init__(self, tokenizer: Tokenizer, task_dir: str):
        super(KVRetrievalTask, self).__init__(tokenizer=tokenizer, task_dir=task_dir)


    def textify_example(self, example: Example) -> str:
        input_str = example["input"]
        target_str = self.get_target(example)
        return f"{input_str}\n{target_str}"

    def get_question(self, example: Example) -> str:
        return example["question"]

    def get_prompt(self, example: Example) -> str:
        input_str = example["input"]
        return f"{input_str}"

    def get_target(self, example: Example) -> str:
        target = f"{example['groundtruth']}"
        return target

    def extract_result(self, prediction):
        return prediction

    def evaluate(self, prediction, example):
        ground_truth = self.get_target(example).strip()
        prediction = prediction.split("\n")[0].strip()
        accuracy = 1.0 if ground_truth.lower() in prediction.lower() else 0.0

        metrics = {"accuracy": accuracy}
        return metrics

    @classproperty
    def get_kth_tasks(
        cls,
    ) -> Dict[str, "KVRetrievalTask"]:
        tasks = {
            k: v
            for k, v in BaseTask.tasks.items()
            if k.startswith("lost_in_middle/kv_retrieval") and v is not KVRetrievalTask
        }
        return tasks  # type: ignore

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        return generation
    
KV_RETRIEVAL_TASKS: Dict[str, Type[KVRetrievalTask]] = {}
GOLD_POSITIONS = [0, 49, 99, 149, 199, 249, 299]

# GOLD_POSITIONS = [49, 99]

for gold_index in GOLD_POSITIONS:
    cap_task_name = f"KVRETRIEVAL-{gold_index}"
    task_cls = type(
        cap_task_name,
        (KVRetrievalTask,),
        {"dataset_dirs": [f"lost_in_middle/kv_retrieval/{gold_index}"]},
    )
    KV_RETRIEVAL_TASKS[f"{gold_index}"] = task_cls

if __name__ == "__main__":
    for gold_index in GOLD_POSITIONS:
        build_task_file("/fsx-llm/shared/eval/datasets/lost_in_middle/kv_retrieval/kv-retrieval-300_keys.jsonl", gold_index)
