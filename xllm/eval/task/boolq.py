from typing import List, Tuple

from xllm.eval.task.base import ChoiceTask, Example


# BoolQ example:
# {
#     "question": "do iran and afghanistan speak the same language",
#     "title": "Persian language",
#     "answer": true,
#     "passage": "Persian (/ˈpɜːrʒən, -ʃən/), also known by its endonym Farsi "
#                "(فارسی fārsi (fɒːɾˈsiː) ( listen)), is one of the Western Iranian "
#                "languages within the Indo-Iranian branch of the Indo-European language "
#                "family. It is primarily spoken in Iran, Afghanistan (officially known "
#                "as Dari since 1958), and Tajikistan (officially known as Tajiki since "
#                "the Soviet era), and some other regions which historically were Persianate "
#                "societies and considered part of Greater Iran. It is written in the Persian "
#                "alphabet, a modified variant of the Arabic script, which itself evolved from "
#                "the Aramaic alphabet.",
# }


class BoolQTask(ChoiceTask):
    dataset_dirs = ["boolq"]
    fewshot_mode = "first"
    n_fewshot = 0
    sep = " "
    fewshot_file = "train.jsonl"
    eval_file = "dev.jsonl"
    context_format = "{title}\n{passage}\nQuestion: {question}\nAnswer:"
    max_text_len = 512

    def textify_example(self, example: Example) -> str:
        context = self.context_format.format_map(example)
        answer = self.choices(example)[self.label(example)]
        return f"{context} {answer}"

    def get_text_completion(self, example: Example) -> List[Tuple[str, str]]:
        context = self.context_format.format_map(example)
        return [(f"{context} {c}", c) for c in self.choices(example)]

    def label(self, example: Example) -> int:
        return int(example["answer"])

    def choices(self, example: Example) -> List[str]:
        return ["no", "yes"]
