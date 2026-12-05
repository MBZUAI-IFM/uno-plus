from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example


# PIQA example
# {
#     "goal": "When boiling butter, when it's ready, you can",
#     "sol1": "Pour it onto a plate",
#     "sol2": "Pour it into a jar",
#     "label": 1,
# }


class PIQATask(ChoiceTask):
    dataset_dirs = ["piqa"]
    fewshot_mode = "first"
    n_fewshot = 0
    sep = " "
    fewshot_file = "train.jsonl"
    eval_file = "valid.jsonl"
    context_format = "Question: {goal}\nAnswer:"
    max_text_len = 384

    def textify_example(self, example: Example) -> str:
        context = self.context_format.format_map(example)
        answer = self.choices(example)[self.label(example)]
        return f"{context} {answer}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        context = self.context_format.format_map(example)
        return [(f"{context} {c}", c) for c in self.choices(example)]

    def label(self, example: Example) -> int:
        return example["label"]

    def choices(self, example: Example) -> List[str]:
        choices = [example["sol1"], example["sol2"]]
        return [c.strip() for c in choices]
