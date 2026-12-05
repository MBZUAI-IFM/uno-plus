import re
from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example


# HellaSwag example
# {
#     "ind": 4,
#     "activity_label": "Removing ice from car",
#     "ctx_a": "Then, the man writes over the snow covering the window of a car, "
#              "and a woman wearing winter clothes smiles.",
#     "ctx_b": "then",
#     "ctx": "Then, the man writes over the snow covering the window of a car, "
#            "and a woman wearing winter clothes smiles. then",
#     "split": "train",
#     "split_type": "indomain",
#     "label": 3,
#     "endings": [
#         ", the man adds wax to the windshield and cuts it.",
#         ", a person board a ski lift, while [...] snow as the we girls sled.",
#         ", the man puts on a christmas coat, knitted with netting.",
#         ", the man continues removing the snow on his car.",
#     ],
#     "source_id": "activitynet~v_-1IBHYS3L-Y",
# }


class HellaSwagTask(ChoiceTask):
    dataset_dirs = ["hellaswag"]
    fewshot_mode = "first"
    n_fewshot = 0
    sep = " "
    fewshot_file = "train.jsonl"
    eval_file = "val.jsonl"
    context_format = "{activity_label}: {ctx}"
    max_text_len = 256

    def textify_example(self, example: Example) -> str:
        context = self.preprocess(self.context_format.format_map(example))
        answer = self.choices(example)[self.label(example)]
        return f"{context} {answer}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        context = self.preprocess(self.context_format.format_map(example))
        return [(f"{context} {e}", e) for e in self.choices(example)]

    def label(self, example: Example) -> int:
        return int(example["label"])

    def choices(self, example: Example) -> List[str]:
        return [self.preprocess(e) for e in example["endings"]]

    def preprocess(self, text):
        text = text.strip()
        # NOTE: Brackets are artifacts of the WikiHow dataset portion of HellaSwag.
        text = text.replace(" [title]", ". ")
        text = re.sub("\\[.*?\\]", "", text)
        text = text.replace("  ", " ")
        return text
