from typing import List, Dict, Tuple
import re
import numpy as np
import string

from xllm.data.tokenizer import Tokenizer
from xllm.eval.task.base import GenerationTask, Example
from xllm.eval.utils import exact_match_score

# MMLU_Pro example
# {
#     'question_id': 70,
#     'question': 'Typical advertising regulatory bodies suggest, for example that adverts must not: encourage _________, cause unnecessary ________ or _____, and must not cause _______ offence.',
#     'options': 
#         [
#             'Safe practices, Fear, Jealousy, Trivial',
#             'Unsafe practices, Distress, Joy, Trivial',
#             'Safe practices, Wants, Jealousy, Trivial',
#             'Safe practices, Distress, Fear, Trivial',
#             'Unsafe practices, Wants, Jealousy, Serious',
#             'Safe practices, Distress, Jealousy, Serious',
#             'Safe practices, Wants, Fear, Serious',
#             'Unsafe practices, Wants, Fear, Trivial',
#             'Unsafe practices, Distress, Fear, Serious'
#         ],
#     'answer': 'I',
#     'answer_index': 8,
#     'cot_content': '',
#     'category': 'business',
#     'src': 'ori_mmlu-business_ethics'
# }

def eval_normalizer(s: str) -> str:
    if not s:
        return ""
    text = s.strip()
    mc_patterns = [
        r"[Tt]he correct answer is \((A|B|C|D|E|F|G|H|I|J)\)",
        r"correct answer is \((A|B|C|D|E|F|G|H|I|J)\)",
        r"\((A|B|C|D|E|F|G|H|I|J)\)",
    ]
    for p in mc_patterns:
        m = re.search(p, text)
        if m:
            return m.group(1)
    return text

class MMLUProCoTTask(GenerationTask):
    dataset_dirs = ["mmlu_pro_cot"]
    fewshot_mode = "first"
    n_fewshot = 5
    metrics = ["em", "nll"]
    sep = "\n\n"
    eval_file = "test.jsonl"
    fewshot_file = "prompt.jsonl"


    question_prefix = "Question:"
    target_prefix = "Answer:"
    max_text_len = 4096
    max_gen_len = 512
    description = "The following are multiple choice questions (with answers) about {topic}. Think step by step and then finish your answer with \"the answer is (X)\" where X is the correct letter choice.\n"

    def _format_choices(self, options: List[str]) -> str:
        letters = string.ascii_uppercase  # A, B, C, ...
        lines = []
        for i, opt in enumerate(options):
            lines.append(f"{letters[i]}. {opt}")
        return "\n".join(lines)

    def get_fewshot(
        self, example: Example, rng: np.random.RandomState
    ) -> List[Example]:
        cat = example["category"]  
        same_cat = [ex for ex in self._all_fewshot_examples if ex.get("category") == cat]
        self._all_fewshot_examples = self._load_fewshot_file()
        if self.fewshot_mode == "index":
            fewshot_examples = [
                self._all_fewshot_examples[k] for k in self.fewshot_index
            ]
        elif self.fewshot_mode == "first":
            fewshot_examples = self._all_fewshot_examples[: self.n_fewshot]
        elif self.fewshot_mode == "random":
            idxs = rng.choice(range(len(same_cat)), n, replace=False)
            fewshot_examples = [same_cat[i] for i in idxs]
        else:
            raise ValueError(f"Fewshot strategy {self.fewshot_mode} not supported")
        return fewshot_examples


    def textify_example(self, example: Example) -> str:
        return f"{self.get_prompt(example)} {self.get_target(example)}"

    def get_prompt(self, example: Example) -> str:
        choices_str = self._format_choices(example["options"])
        return (
            f"{self.question_prefix}\n"
            f"{example['question']}\n"
            f"Options:\n{choices_str}\n"
            f"{self.target_prefix}"
        )

    def process(self, example: Example, rng: np.random.RandomState):
        fewshot = [self.textify_example(ex) for ex in self.get_fewshot(example, rng)]

        prompt = self.get_prompt(example)
        prompt = self.sep.join([self.description.format(topic=example['category'])] + fewshot + [prompt])
        target = self.get_target(example)

        text = prompt + " " + target  # TODO: target prompt sep

        input_tokens, target_tokens = self.get_input_output_tokens(text, target)
        return {
            "raw": example,
            "text_x": [input_tokens],
            "text_y": [target_tokens],
            "prompt": prompt,
        }


    def get_target(self, example: Example) -> str:
        return example["cot_content"] if example["cot_content"] else f"The answer is ({example['answer']})."
    

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        generation = generation.split("Question:")[0]
        return generation


    def evaluate(self, prediction: str, example: Example) -> Dict[str, float]:
        ground_truths = [self.get_target(example)]
        sample_metrics = {
            "em": 100 * exact_match_score(prediction, ground_truths, self.eval_normalizer),
        }
        return sample_metrics

    def eval_normalizer(self, answer: str) -> str:
        return eval_normalizer(answer)