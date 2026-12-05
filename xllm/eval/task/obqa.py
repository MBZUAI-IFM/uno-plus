from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example


# OpenBookQA example
# {
#    "question": "A person wants to start saving money so that they can afford a nice vacation at the end of the year. After looking over their budget and expenses, they decide the best way to save money is to",
#    "choices": {
#        "A": "make more phone calls",
#        "B": "quit eating lunch out",
#        "C": "buy less with monopoly money",
#        "D": "have lunch with friends",
#    },
#    "label": "B",
# }


class OBQATask(ChoiceTask):
    dataset_dirs = ["obqa"]
    fewshot_mode = "first"
    n_fewshot = 0
    sep = " "
    fewshot_file = "train.jsonl"
    eval_file = "test.jsonl"
    context_format = "{question}"
    max_text_len = 256

    def textify_example(self, example: Example) -> str:
        context = self.context_format.format_map(example)
        answer = self.choices(example)[self.label(example)]
        return f"{context} {answer}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        context = self.context_format.format_map(example)
        return [(f"{context} {c}", c) for c in self.choices(example)]

    def label(self, example: Example) -> int:
        mapping = {"A": 0, "B": 1, "C": 2, "D": 3}
        return mapping[example["label"]]

    def choices(self, example: Example) -> List[str]:
        choices = [example["choices"][c].strip() for c in ["A", "B", "C", "D"]]
        return choices
