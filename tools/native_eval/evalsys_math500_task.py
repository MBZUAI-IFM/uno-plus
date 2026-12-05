#!/usr/bin/env python3
"""Register an xLLM eval task for Math-500.

The repo's math task stack already carries everything Math-500 needs:
`MATHMiniTask` (xllm/eval/task/math.py:433) points at `dataset_dirs=["math-mini"]`
with `eval_file="test.jsonl"`, and `eval/tasks/math-mini/test.jsonl` is
materialised from `HuggingFaceH4/MATH-500` by evalsys_dataset_probe.py.
`get_task` special-cases only names starting with `math_`/`math-mini_`, so the
stock name for the mini set is `math-mini` -- no new task class is strictly
required.

What this file adds is the zero-shot, boxed-answer variant that is actually
comparable to AIME24/25/26:

  * `MATHMiniTask` inherits Minerva 4-shot prompting (`n_fewshot = 4`,
    `fewshot_mode = "index"`) and therefore needs a `train.jsonl` few-shot pool
    next to the test file.  AIME24/25/26 are 0-shot, and a 36B base model at
    step 30 has no business being compared across prompt formats.
  * AIME answers are integers scored by `_extract_aime_answer`; MATH-500 needs
    the LaTeX/`\\boxed{}` normalisation that `MATHTask.evaluate` already does.

So `MATH500Task` is `MATHMiniTask` with 0 shots, a boxed-answer instruction and
`acc` reported alongside `em`/`f1`.  Registering it is a subclass assignment:
`BaseTask.__init_subclass__` (xllm/eval/task/base.py:11) fills `BaseTask.tasks`.

Import this module (evalsys_eval_entry.py does) before `--valid.tasks_str` is
parsed, so `--valid.tasks_str math500` resolves.
"""

from __future__ import annotations

from typing import Dict, List

from xllm.eval.task.math import MATHMiniTask, MATHTask
from xllm.eval.utils import exact_match_score, f1_score


class MATH500Task(MATHMiniTask):
    """Zero-shot Math-500 (`HuggingFaceH4/MATH-500`), 500 problems.

    `metrics` deliberately keeps the parent `["em", "f1", "nll"]` and adds
    `acc`: `em`/`f1` come from MATHTask's Minerva normalisation, and `acc` is
    the plain exact-match a reader expects from a "Math-500" number.
    """

    dataset_dirs = ["math-mini"]
    eval_file = "test.jsonl"
    metrics = ["em", "f1", "acc"]
    # 0-shot: comparable to aime24/25/26, and needs no few-shot train.jsonl.
    n_fewshot = 0
    fewshot_index: List[int] = []
    max_text_len = 2048
    max_gen_len = 1024
    prompt_prefix_instructions = (
        "Please reason step by step and put your final answer in \\boxed{}."
    )

    def get_prompt(self, example) -> str:
        prompt = (example.get("problem") or example.get("question")
                  or example.get("completion_input"))
        assert prompt is not None, "MATH-500 examples need a `problem` field"
        return f"{self.prompt_prefix_instructions}\n\n{prompt}"

    def postprocess(self, tokens: List[int]) -> str:
        generation = self.tokenizer.decode(tokens, cut_at_eos=True)
        return generation.split("\nQuestion:")[0].strip()

    def evaluate(self, prediction: str, example) -> Dict[str, float]:
        # MATHTask.evaluate normalises with the Minerva pipeline and scores the
        # gold set the same way, so reuse it and just add a bare `acc`.
        scores = dict(MATHTask.evaluate(self, prediction, example))
        scores["acc"] = scores["em"]
        return scores


__all__ = ["MATH500Task"]