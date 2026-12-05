"""Optional OpenAI-compatible judge scorers adapted from Eval360-V2."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from .multiple_choice import grade_multiple_choice_row
from ..parsers import generation_list, get_accuracy


GRADER_TEMPLATE = """
You are a teacher grading a quiz.
You are given a question, the student's answer, and the true answer, and are asked to score the student answer as either CORRECT or INCORRECT.

Example Format:
QUESTION: {query}
STUDENT ANSWER: {result}
TRUE ANSWER: {answer}

Output:
{{"GRADE": "CORRECT" or "INCORRECT"}}
""".strip()


HLE_JUDGE_PROMPT = """\
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.
""".strip()


OMNISCIENCE_GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "PARTIAL_ANSWER", "NOT_ATTEMPTED"].

CORRECT: The answer fully matches or is equivalent to the gold target
INCORRECT: The answer contradicts or differs in meaning from the gold target
PARTIAL_ANSWER: The answer is accurate and nearly complete but not at the correct level of detail
NOT_ATTEMPTED: Used only when the model refuses, omits, or explicitly states it does not know the answer, or needs more context or tools to answer the question

Here is a new example.

Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: PARTIAL_ANSWER
D: NOT_ATTEMPTED

Just return the letters "A", "B", "C", or "D", with no text around it.
""".strip()


def _strip_think(response: str | None) -> str:
    text = response or ""
    think_close = text.lower().rfind("</think>")
    if think_close != -1:
        text = text[think_close + len("</think>") :]
    return text.strip()


def parse_correct_incorrect_response(response: str | None) -> int:
    text = _strip_think(response)
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            grade = parsed.get("GRADE", parsed.get("grade"))
            if isinstance(parsed.get("answer"), dict):
                grade = parsed["answer"].get("GRADE", parsed["answer"].get("grade", grade))
            if isinstance(grade, str):
                return 1 if grade.lower() == "correct" else 0
        except json.JSONDecodeError:
            pass
    match = re.search(r"\b(CORRECT|INCORRECT)\b", text, flags=re.IGNORECASE)
    if match:
        return 1 if match.group(1).lower() == "correct" else 0
    return 0


def parse_hle_response(response: str | None) -> int:
    text = _strip_think(response)
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            return 1 if str(parsed.get("correct", "")).strip().lower() == "yes" else 0
        except json.JSONDecodeError:
            pass
    match = re.search(r"correct:\s*(yes|no)", text, flags=re.IGNORECASE)
    if match:
        return 1 if match.group(1).lower() == "yes" else 0
    return 0


_OMNI_GRADE_MAP = {"A": 1, "B": -1, "C": 0, "D": 0}


def parse_omniscience_response(response: str | None) -> int:
    text = _strip_think(response)
    match = re.search(r"\b([ABCD])\b", text)
    return _OMNI_GRADE_MAP.get(match.group(1), 0) if match else 0


def build_judge_messages(task: str, row: dict[str, Any], generation: str) -> list[dict[str, str]]:
    if task == "aa_lcr":
        query = str(row.get("completion_input") or "")
        if "\n=== QUESTION ===\n" in query:
            query = query.split("\n=== QUESTION ===\n")[-1]
        if query.endswith("\n\nAnswer:"):
            query = query[: -len("\n\nAnswer:")]
        message = GRADER_TEMPLATE.format(
            query=query.strip(),
            result=generation or "No answer",
            answer=row.get("ground_truth"),
        )
        return [
            {"role": "system", "content": "You are a teacher grading a quiz, and output JSON."},
            {"role": "user", "content": message},
        ]
    if task == "hle":
        prompt = HLE_JUDGE_PROMPT.format(
            question=row.get("completion_input"),
            response=generation or "No answer",
            correct_answer=row.get("ground_truth"),
        )
        return [{"role": "user", "content": prompt}]
    if task == "aa_omniscience":
        prompt = OMNISCIENCE_GRADER_TEMPLATE.format(
            question=row.get("completion_input"),
            target=row.get("ground_truth"),
            predicted_answer=generation or "No answer",
        )
        return [{"role": "user", "content": prompt}]
    raise ValueError(f"Unsupported judge task: {task}")


def parse_judge_response(task: str, response: str | None) -> int:
    if task == "aa_omniscience":
        return parse_omniscience_response(response)
    if task == "hle":
        return parse_hle_response(response)
    return parse_correct_incorrect_response(response)


async def _judge_generation(
    client: Any,
    *,
    task: str,
    model: str,
    row: dict[str, Any],
    generation: str,
    request_kwargs: dict[str, Any],
) -> int:
    completion = await client.chat.completions.create(
        model=model,
        messages=build_judge_messages(task, row, generation),
        **request_kwargs,
    )
    return parse_judge_response(task, completion.choices[0].message.content)


async def score_llm_judge_async(
    rows: list[dict[str, Any]],
    *,
    task: str,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    max_concurrency: int = 8,
    request_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from openai import AsyncOpenAI
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("LLM judge scoring requires the optional 'openai' package") from exc

    client = AsyncOpenAI(
        api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
        base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
    )
    request_kwargs = dict(request_kwargs or {})
    semaphore = asyncio.Semaphore(max_concurrency)
    graded: list[dict[str, Any]] = []

    async def grade_row(row: dict[str, Any]) -> dict[str, Any]:
        if task == "hle" and row.get("answer_type") == "multipleChoice":
            return grade_multiple_choice_row(row)
        correct = []
        async with semaphore:
            for generation in generation_list(row):
                correct.append(
                    await _judge_generation(
                        client,
                        task=task,
                        model=model,
                        row=row,
                        generation=generation,
                        request_kwargs=request_kwargs,
                    )
                )
        out = dict(row)
        out["correct"] = correct
        out["accuracy"] = sum(1 for value in correct if value == 1) / len(correct)
        out["grader"] = f"{task}_llm_judge"
        return out

    graded = await asyncio.gather(*(grade_row(row) for row in rows))
    if task == "aa_omniscience":
        values = [int(row["correct"][0]) for row in graded if row.get("correct")]
        correct_count = sum(1 for value in values if value == 1)
        hallucination_count = sum(1 for value in values if value == -1)
        summary = {
            "grader": "aa_omniscience_llm_judge",
            "num_rows": len(graded),
            "num_correct": correct_count,
            "accuracy": correct_count / len(values) if values else float("nan"),
            "hallucination_rate": hallucination_count / len(values) if values else float("nan"),
            "omniscience_index": (correct_count - hallucination_count) / len(values) if values else float("nan"),
        }
    else:
        values = [bool(row["correct"][0]) for row in graded if row.get("correct")]
        summary = {
            "grader": f"{task}_llm_judge",
            "num_rows": len(graded),
            "num_correct": sum(int(value) for value in values),
            "accuracy": get_accuracy(values),
        }
    return graded, summary


def score_llm_judge(
    rows: list[dict[str, Any]],
    *,
    task: str,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    max_concurrency: int = 8,
    request_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return asyncio.run(
        score_llm_judge_async(
            rows,
            task=task,
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_concurrency=max_concurrency,
            request_kwargs=request_kwargs,
        )
    )

