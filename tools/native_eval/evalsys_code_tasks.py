#!/usr/bin/env python3
"""Chat-templated code tasks for the masked-decoder eval (registered on import).

humanevalc (164, openai/openai_humaneval) and mbppc (500, google-research-datasets/mbpp
"full" test split), stored under eval/tasks/{humanevalc,mbppc}/test.jsonl.

Prompt: the rendered chat template (same as evalsys_chat_tasks: user turn +
add_generation_prompt, leading BOS string removed; xllm re-adds the BOS id).

Scoring is deliberately NOT done inside the GPU job: the repo's executor
(xllm.eval.utils.is_valid_code: exec in a subprocess with HumanEval's
reliability_guard, which its own docstring says is "NOT a security sandbox") runs
model-written code.  The GPU job only records generations + decode stats;
evalsys_score_code.py runs is_valid_code unchanged, later, in a memory-capped
CPU-partition Slurm job.  evaluate() here reports has_code/finished/gen_tokens.
"""
from __future__ import annotations

import re
from typing import Dict, List

from xllm.eval.task.base import GenerationTask

from evalsys_chat_tasks import _ChatMixin

HE_INSTR = ("Complete the following Python function. Return the complete function "
            "(including the signature and any needed imports) in a single ```python code block.")
MBPP_INSTR = ("Write a Python function for the task below. Your code should pass the example "
              "tests. Return the solution in a single ```python code block.")

_FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)
STOP = "<|ifm|im_end|>"


def extract_code(text: str) -> str:
    """Last fenced code block of the final answer (text cut at im_end; reasoning dropped)."""
    text = text.split(STOP)[0]
    if "</ifm|think>" in text:
        tail = text.split("</ifm|think>")[-1]
        if _FENCE.search(tail):
            text = tail
    blocks = _FENCE.findall(text)
    return blocks[-1] if blocks else ""


class _CodeChat(_ChatMixin, GenerationTask):
    eval_file = "test.jsonl"
    metrics = ["has_code", "finished", "gen_tokens"]

    def _render(self, user: str) -> str:
        """Like _ChatMixin._render but WITHOUT the math \\boxed{} instruction (diag 2585007 bug)."""
        hf = self.tokenizer._tokenizer
        s = hf.apply_chat_template([{"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)
        bos = hf.bos_token or ""
        return s[len(bos):] if bos and s.startswith(bos) else s

    def evaluate(self, prediction: str, example) -> Dict[str, float]:
        out = self._extra(prediction)
        out.pop("boxed", None)
        return {"has_code": 100.0 if extract_code(prediction) else 0.0, **out}


class HumanEvalChatTask(_CodeChat):
    dataset_dirs = ["humanevalc"]

    def get_prompt(self, example) -> str:
        return self._render(f"{HE_INSTR}\n\n```python\n{example['prompt']}```")


class MBPPChatTask(_CodeChat):
    dataset_dirs = ["mbppc"]

    def get_prompt(self, example) -> str:
        tests = "\n".join(example["test_list"])
        return self._render(f"{MBPP_INSTR}\n\nTask: {example['text']}\n\nExample tests:\n```python\n{tests}\n```")


def build_program(task: str, raw: dict, generation: str) -> tuple:
    """(code, test) for is_valid_code, mirroring xllm's HumanEval/MBPP test construction."""
    code = extract_code(generation)
    if task.startswith("humanevalc"):
        ep = raw["entry_point"]
        if f"def {ep}" not in code:  # body-only answer: complete the given prompt
            code = raw["prompt"] + code
        else:  # keep the prompt's imports/helpers available
            header = "\n".join(l for l in raw["prompt"].split("\n")
                               if l.startswith(("import ", "from ")))
            code = header + "\n" + code
        return code, raw["test"] + f"\ncheck({ep})"
    tests = "\n".join([raw.get("test_setup_code", "") or ""] + raw["test_list"]
                      + (raw.get("challenge_test_list") or []))
    return code, tests.replace("\r", "")


class HumanEvalChatS16Task(HumanEvalChatTask):  # first 16 problems, for diagnostics
    dataset_dirs = ["humanevalc_s16"]
