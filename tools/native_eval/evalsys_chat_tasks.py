#!/usr/bin/env python3
"""Chat-templated math tasks for the MoVA LoRA run (registered on import).

Why these exist (vs. `math500` / stock `aime24`):
  * Training data (tools/data_prep/prepare_mova_ot3_arrow.py:_encode_chat) is
    `apply_chat_template(messages, add_generation_prompt=True)` + reasoning +
    answer + EOS.  The stock tasks feed raw "Please reason..." text after BOS,
    which is off-distribution.  Here the prompt is the rendered template with
    the leading BOS *string* removed (xllm's encode(bos=True) re-adds the BOS
    id); verified token-identical to apply_chat_template(tokenize=True).
  * `math-mini/test.jsonl` stores the gold as a bare answer (no \\boxed), and
    `normalize_final_answer` returns un-boxed input *unnormalised*, so the stock
    MATH scorer compares a normalised prediction to a raw gold.  Here the gold
    is wrapped in \\boxed{} first so both sides take the same path.
  * Scoring is strict: a prediction with no \\boxed{} scores 0 (stock AIME
    falls back to "last integer in the text", which rewards truncated output).
    `acc_lenient` keeps the stock AIME extractor for comparison.
  * Extra per-example metrics: `finished` (EOS emitted within GENLEN, i.e. not
    truncated), `boxed` (a \\boxed{} is present), `gen_tokens`.
  * max_gen_len is raised so --valid.gen_seq_len (GENLEN) is the only cap
    (runner.py:175 uses min(task.max_gen_len, gen_seq_len)); MATH500Task
    capped at 1024.

Task names: math500c (500), math500c_s200 (seeded 200 subset, see
eval/tasks/math500c_s200/INDICES.txt), aime24c, aime25c, aime26c.
"""

from __future__ import annotations

from typing import Dict, List

from xllm.eval.task.math import (
    AIMETask,
    MATHMiniTask,
    _extract_aime_answer,
    _extract_result_from_boxed,
    normalize_final_answer,
)
from xllm.eval.utils import is_equiv

import re

_CANON = [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
          ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""),
          ("\\%", ""), ("%", ""), ("$", ""), (" ", "")]


def _canon(x: str) -> str:
    x = str(x)
    for a, b in _CANON:
        x = x.replace(a, b)
    x = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", x)
    x = x.rstrip(".")
    return x


INSTR = "Please reason step by step and put your final answer in \\boxed{}."


class _ChatMixin:
    n_fewshot = 0
    fewshot_index: List[int] = []
    max_text_len = 4096
    max_gen_len = 65536
    _last_finished = False
    _last_ntok = 0

    def _render(self, question: str) -> str:
        hf = self.tokenizer._tokenizer
        s = hf.apply_chat_template(
            [{"role": "user", "content": f"{INSTR}\n\n{question}"}],
            tokenize=False, add_generation_prompt=True)
        bos = hf.bos_token or ""
        if bos and s.startswith(bos):
            s = s[len(bos):]
        return s

    def process(self, example, rng):
        return {"raw": example, "prompt": self.get_prompt(example)}

    def get_prompt(self, example) -> str:
        q = example.get("problem") or example.get("question") or example.get("completion_input")
        assert q is not None
        return self._render(q)

    def postprocess(self, tokens: List[int]) -> str:
        eos = self.tokenizer.eos_id
        self._last_finished = eos in tokens
        self._last_ntok = tokens.index(eos) if eos in tokens else len(tokens)
        return self.tokenizer.decode(tokens, cut_at_eos=True).strip()

    def _extra(self, prediction: str) -> Dict[str, float]:
        return {
            "finished": 100.0 if self._last_finished else 0.0,
            "boxed": 100.0 if "\\boxed" in prediction else 0.0,
            "gen_tokens": float(self._last_ntok),
        }


class MATH500ChatTask(_ChatMixin, MATHMiniTask):
    dataset_dirs = ["math500c"]
    eval_file = "test.jsonl"
    metrics = ["acc", "finished", "boxed", "gen_tokens"]

    def evaluate(self, prediction: str, example) -> Dict[str, float]:
        gold_raw = str(example.get("ground_truth") or example.get("answer") or example["solution"])
        if "\\boxed" not in gold_raw:
            gold_raw = "\\boxed{" + gold_raw + "}"
        gold = normalize_final_answer(gold_raw)
        ok = False
        if _extract_result_from_boxed(prediction):
            pred = normalize_final_answer(prediction)
            ok = pred.strip() == gold.strip() or _canon(pred) == _canon(gold)
            if not ok:
                try:
                    ok = bool(is_equiv(pred, gold))
                except Exception:
                    ok = False
        return {"acc": 100.0 if ok else 0.0, **self._extra(prediction)}


class MATH500ChatS200Task(MATH500ChatTask):
    dataset_dirs = ["math500c_s200"]


class _AIMEChat(_ChatMixin, AIMETask):
    dataset_dirs: List[str] = []
    metrics = ["acc", "acc_lenient", "finished", "boxed", "gen_tokens"]

    def evaluate(self, prediction: str, example) -> Dict[str, float]:
        gts = example.get("ground_truth", example.get("answer", ""))
        gts = gts if isinstance(gts, list) else [gts]
        golds = [_extract_aime_answer(g) for g in gts]
        lenient = _extract_aime_answer(prediction)
        boxed = _extract_result_from_boxed(prediction)
        strict = _extract_aime_answer(boxed) if boxed else ""
        return {
            "acc": 100.0 if strict and strict in golds else 0.0,
            "acc_lenient": 100.0 if lenient and lenient in golds else 0.0,
            **self._extra(prediction),
        }


class AIME24ChatTask(_AIMEChat):
    dataset_dirs = ["aime24c"]


class AIME25ChatTask(_AIMEChat):
    dataset_dirs = ["aime25c"]


class AIME26ChatTask(_AIMEChat):
    dataset_dirs = ["aime26c"]
