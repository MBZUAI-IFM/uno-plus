from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example

# WinoGrande example
#
# {
#     "qID": "3FCO4VKOZ4BJQ6IFC0VAIBK4KTWE7U-2",
#     "sentence": "Sarah was a much better surgeon than Maria so _ always got the easier cases.",
#     "option1": "Sarah",
#     "option2": "Maria",
#     "answer": "2",
# }


class WinoGrandeTask(ChoiceTask):
    dataset_dirs = ["winogrande_1.1"]
    n_fewshot = 0
    fewshot_mode = "first"
    sep = " "
    fewshot_file = "train_l.jsonl"
    eval_file = "dev.jsonl"
    max_text_len = 256

    def textify_example(self, example: Example) -> str:
        prefix, suffix = self.prefix_suffix(example)
        answer = self.choices(example)[self.label(example)]
        return f"{prefix} {answer} {suffix}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        prefix, suffix = self.prefix_suffix(example)
        return [(f"{prefix} {c} {suffix}", f"{suffix}") for c in self.choices(example)]

    def prefix_suffix(self, example: Example) -> Tuple[str, str]:
        sentence = example["sentence"]
        pronoun_loc = sentence.index("_")
        prefix = sentence[:pronoun_loc].rstrip()
        suffix = sentence[pronoun_loc + 1 :].strip()
        return prefix, suffix

    def label(self, example: Example) -> int:
        return eval(example["answer"]) - 1

    def choices(self, example: Example) -> List[str]:
        choices = [example["option1"], example["option2"]]
        return [c.strip() for c in choices]
