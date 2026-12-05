from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example

# SIQA example
# {
#     "context": "Cameron decided to have a barbecue and gathered her friends together.",
#     "question": "How would Others feel as a result?",
#     "answerA": "like attending",
#     "answerB": "like staying home",
#     "answerC": "a good friend to have",
#     "label": 1,
# }


class SIQATask(ChoiceTask):
    dataset_dirs = ["siqa"]
    fewshot_mode = "first"
    n_fewshot = 0
    sep = " "
    fewshot_file = "train.jsonl"
    eval_file = "dev.jsonl"
    context_format = "{context} Q: {question} A:"
    max_text_len = 256

    def textify_example(self, example: Example) -> str:
        context = self.context_format.format_map(example)
        answer = self.choices(example)[self.label(example)]
        return f"{context} {answer}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        context = self.context_format.format_map(example)
        return [(f"{context} {c}", c) for c in self.choices(example)]

    def label(self, example: Example) -> int:
        return example["label"] - 1

    def choices(self, example: Example) -> List[str]:
        choices = [example["answerA"], example["answerB"], example["answerC"]]
        return [c.strip() for c in choices]
