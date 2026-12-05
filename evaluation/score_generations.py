"""Score nano-vllm-uno generation JSONL files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .benchmarks import get_benchmark, list_benchmarks
from .graders.code import score_code
from .graders.llm_judge import score_llm_judge
from .graders.math import score_math
from .graders.multiple_choice import score_multiple_choice
from .parsers import (
    apply_parser,
    load_source_records,
    merge_source_metadata,
    read_jsonl,
    write_json,
    write_jsonl,
)


MATH_TASKS = {"gsm8k", "math500", "aime24", "aime25", "aime26"}
MC_TASKS = {
    "arc_c",
    "arc_challenge",
    "arc_challenge_25shot",
    "gpqa",
    "gpqa_diamond",
    "mmlu",
    "mmlu_pro",
}
CODE_TASKS = {"humaneval", "mbpp"}
JUDGE_TASKS = {"aa_lcr", "aa_omniscience"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        help=(
            "Use canonical task, parser, data, and timeout defaults. Available: "
            + ", ".join(list_benchmarks())
        ),
    )
    parser.add_argument("--task")
    parser.add_argument("--parser")
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument(
        "--generation-summary",
        type=Path,
        help="Optional summary JSON emitted by examples/run_aime25_dp.py.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Original dataset JSONL; used to merge metadata such as HLE answer_type.",
    )
    parser.add_argument("--timeout", type=float)
    parser.add_argument(
        "--grader-num-processes",
        type=int,
        default=min(64, os.cpu_count() or 1),
        help="Worker count for aggregate LCB code grading.",
    )
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    parser.add_argument("--judge-api-key")
    parser.add_argument("--judge-max-concurrency", type=int, default=8)
    parser.add_argument("--judge-temperature", type=float)
    parser.add_argument("--judge-max-tokens", type=int)
    parser.add_argument("--judge-reasoning-effort")
    return parser.parse_args()


def judge_request_kwargs(args: argparse.Namespace) -> dict:
    request_kwargs = {}
    if args.judge_temperature is not None:
        request_kwargs["temperature"] = args.judge_temperature
    if args.judge_max_tokens is not None:
        request_kwargs["max_tokens"] = args.judge_max_tokens
    if args.judge_reasoning_effort:
        request_kwargs["extra_body"] = {
            "chat_template_kwargs": {
                "reasoning_effort": args.judge_reasoning_effort,
            },
        }
    return request_kwargs


def main() -> None:
    args = parse_args()
    benchmark = get_benchmark(args.benchmark) if args.benchmark else None
    if args.task is None and benchmark is None:
        raise ValueError("Set --benchmark or --task")
    task = (
        benchmark.task
        if args.task is None
        else args.task.lower().replace("-", "_")
    )
    parser_name = args.parser or (
        benchmark.parser if benchmark is not None else "passthrough"
    )
    if args.data is None and benchmark is not None:
        args.data = benchmark.data_path
    if args.timeout is None:
        args.timeout = (
            benchmark.grader_timeout if benchmark is not None else 10.0
        )

    rows = read_jsonl(args.generations)
    rows = merge_source_metadata(rows, load_source_records(args.data))
    rows = apply_parser(rows, parser_name)
    request_kwargs = judge_request_kwargs(args)

    if task in MATH_TASKS:
        graded, summary = score_math(rows)
    elif task in MC_TASKS:
        graded, summary = score_multiple_choice(rows)
    elif task in CODE_TASKS:
        graded, summary = score_code(rows, task=task, timeout=args.timeout)
    elif task == "lcbv6":
        from .graders.lcb import score_lcbv6

        graded, summary = score_lcbv6(
            rows,
            timeout=int(args.timeout),
            num_processes=args.grader_num_processes,
        )
    elif task == "ifeval":
        from .graders.ifeval import score_ifeval

        graded, summary = score_ifeval(rows)
    elif task == "hle":
        exact_rows = [row for row in rows if row.get("answer_type") != "multipleChoice"]
        if exact_rows and not args.judge_model:
            raise ValueError("HLE exactMatch rows require --judge-model")
        if args.judge_model:
            graded, summary = score_llm_judge(
                rows,
                task=task,
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                max_concurrency=args.judge_max_concurrency,
                request_kwargs=request_kwargs,
            )
        else:
            graded, summary = score_multiple_choice(rows)
            summary["grader"] = "hle_multiple_choice"
    elif task in JUDGE_TASKS:
        if not args.judge_model:
            raise ValueError(f"{task} requires --judge-model")
        graded, summary = score_llm_judge(
            rows,
            task=task,
            model=args.judge_model,
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            max_concurrency=args.judge_max_concurrency,
            request_kwargs=request_kwargs,
        )
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    summary.setdefault("num_generations", len(rows))
    summary.update(
        {
            "task": task,
            "benchmark": benchmark.name if benchmark is not None else None,
            "parser": parser_name,
            "source_generations": str(args.generations),
            "grades_path": str(args.grades),
        }
    )
    if args.generation_summary is not None:
        generation_summary = json.loads(
            args.generation_summary.read_text(encoding="utf-8")
        )
        summary["generation_metrics"] = generation_summary
        for key in (
            "total_output_tokens",
            "elapsed_seconds",
            "output_tokens_per_second",
            "decoder_stats",
            "decoder_tokens_per_sequence_forward",
            "resolved_settings",
        ):
            if key in generation_summary:
                summary[key] = generation_summary[key]
    write_jsonl(args.grades, graded)
    write_json(args.scores, summary)
    print(summary)


if __name__ == "__main__":
    main()
