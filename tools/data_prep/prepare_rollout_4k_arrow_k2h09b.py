#!/usr/bin/env python3
"""Prepare latest K2-Horizon UNO OpenThoughts rollouts as 4K Arrow shards.

This mirrors the previous 4K OpenThoughts preprocessing layout used by the
block-diffusion trainer:
  - 64 contiguous source-id shards, 18,750 rows each for the full 1.2M set
  - input_ids: list<int32>
  - labels: list<int64>, with -100 on prompt tokens and target ids on assistant
    generation tokens
  - source_id: int64

The latest rollout JSONL stores generated text split into `reasoning` and
`answer`. For length-truncated generations with an empty visible answer, the
reasoning text is still the target; do not drop those rows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("ROLLOUT_ROOT", "./rollouts"))
INPUT_DIR = ROOT / "full"
OUT_ROOT = ROOT / "arrow_4k"
TOKENIZER = Path(os.environ.get("TOKENIZER_DIR", "IFM/K2-Horizon-0.9B"))

SEQ_LEN = 4096
MAX_PROMPT = 3072
NUM_SHARDS = 64
TOTAL_ROWS = 1_200_000
IGNORE_INDEX = -100
ROWS_PER_TASK = 60_000

TOK = None
VOCAB_SIZE = None


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init_worker(tokenizer_dir: str) -> None:
    global TOK, VOCAB_SIZE
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    TOK = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if TOK.chat_template is None:
        raise RuntimeError(f"Tokenizer has no chat_template: {tokenizer_dir}")
    VOCAB_SIZE = len(TOK)


def normalized_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    out = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported role: {role!r}")
        if not isinstance(content, str):
            content = ""
        item: dict[str, str] = {"role": role, "content": content}
        if role == "assistant":
            for key in ("think", "think_fast", "think_faster", "reasoning_content", "reasoning"):
                if isinstance(message.get(key), str):
                    item[key] = message[key]
                    break
            else:
                item["reasoning_content"] = ""
        out.append(item)
    if not out:
        raise ValueError("empty messages")
    return out


def render_full_text(prompt_messages: list[dict[str, str]], reasoning: str, answer: str, finish_reason: str) -> tuple[str, str]:
    assert TOK is not None
    prompt_text = TOK.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="high",
    )
    if finish_reason == "length":
        if answer:
            continuation = reasoning + "</ifm|think>" + answer
        else:
            continuation = reasoning
        return prompt_text, prompt_text + continuation

    full_messages = list(prompt_messages) + [
        # The 0.9B IFM chat template consumes reasoning from `think`, while
        # the 7B tokenizer used by the original script accepts reasoning_content.
        {"role": "assistant", "think": reasoning, "reasoning_content": reasoning, "content": answer}
    ]
    full_text = TOK.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort="high",
    )
    return prompt_text, full_text


def encode(row: dict[str, Any], seq_len: int, max_prompt: int) -> tuple[list[int], list[int], dict[str, int]]:
    assert TOK is not None and VOCAB_SIZE is not None
    prompt_messages = normalized_messages(row.get("messages") or [])
    reasoning = row.get("reasoning") or ""
    answer = row.get("answer") or ""
    finish_reason = row.get("finish_reason") or ""
    if not isinstance(reasoning, str) or not isinstance(answer, str):
        raise ValueError("reasoning/answer must be strings or null")
    if not reasoning and not answer:
        raise ValueError("empty target: both reasoning and answer are empty")

    prompt_text, full_text = render_full_text(prompt_messages, reasoning, answer, finish_reason)
    if not full_text.startswith(prompt_text):
        raise ValueError("prompt/full text prefix mismatch")

    prompt = TOK.encode(prompt_text, add_special_tokens=False)
    full = TOK.encode(full_text, add_special_tokens=False)
    if len(full) <= len(prompt):
        raise ValueError("empty tokenized target")

    target = full[len(prompt) :]
    original_prompt_length = len(prompt)
    prompt_cut = len(prompt) > max_prompt
    if prompt_cut:
        keep_tail = max_prompt - 32
        if keep_tail <= 0:
            raise ValueError("max_prompt must be greater than 32")
        prompt = prompt[:32] + prompt[-keep_tail:]

    budget = seq_len - len(prompt)
    if budget <= 0:
        raise ValueError(f"prompt length leaves no target budget: {len(prompt)}")
    target = target[:budget]
    if not target:
        raise ValueError("target was empty after truncation")

    ids = prompt + target
    labels = [IGNORE_INDEX] * len(prompt) + target
    if not (0 < len(prompt) < len(ids) <= seq_len):
        raise ValueError(f"bad encoded lengths: prompt={len(prompt)} ids={len(ids)}")
    if min(ids) < 0 or max(ids) >= VOCAB_SIZE:
        raise ValueError("token id out of tokenizer vocab range")

    counters = {
        "valid_tokens": len(ids),
        "target_tokens": len(target),
        "full_tokens": len(full),
        "prompt_truncated": int(prompt_cut),
        "target_truncated": int(len(full) - original_prompt_length > budget),
        "original_prompt_over_4k": int(original_prompt_length >= seq_len),
        "finish_length": int(finish_reason == "length"),
        "finish_stop": int(finish_reason == "stop"),
        "answer_empty": int(not answer),
        "reasoning_empty": int(not reasoning),
        "incomplete_generation": int(finish_reason == "length"),
    }
    return ids, labels, counters


def task_ids_for_range(start: int, end: int) -> range:
    first = start // ROWS_PER_TASK
    last = (end - 1) // ROWS_PER_TASK
    return range(first, last + 1)


def load_rows_for_range(input_dir: Path, start: int, end: int) -> list[dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for task_id in task_ids_for_range(start, end):
        path = input_dir / f"task-{task_id:02d}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open() as f:
            for line_no, line in enumerate(f, 1):
                obj = json.loads(line)
                source_id = int(obj["source_id"])
                if start <= source_id < end:
                    if source_id in rows:
                        raise ValueError(f"duplicate source_id={source_id} in {path}:{line_no}")
                    rows[source_id] = obj
    expected = end - start
    if len(rows) != expected:
        missing = sorted(set(range(start, end)) - set(rows))[:10]
        raise ValueError(
            f"missing rows for range [{start}, {end}): got={len(rows)} expected={expected} "
            f"first_missing={missing}"
        )
    return [rows[source_id] for source_id in range(start, end)]


def parse_ranks(ranks: str | None, num_shards: int) -> list[int]:
    if not ranks:
        return list(range(num_shards))
    out: list[int] = []
    for part in ranks.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    out = sorted(set(out))
    if any(rank < 0 or rank >= num_shards for rank in out):
        raise ValueError(f"ranks must be in [0, {num_shards - 1}]: {out}")
    return out


def process_rank(args: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    rank, cfg = args
    input_dir = Path(cfg["input_dir"])
    out_root = Path(cfg["out_root"])
    mode = cfg["mode"]
    seq_len = int(cfg["seq_len"])
    max_prompt = int(cfg["max_prompt"])
    rows_per_shard = int(cfg["rows_per_shard"])
    recipe_hash = cfg["recipe_sha256"]

    start = rank * rows_per_shard
    end = start + rows_per_shard
    if mode == "pilot":
        end = min(end, start + int(cfg["pilot_rows_per_shard"]))

    area = out_root / mode
    shards_dir = area / "shards"
    stats_dir = area / "stats"
    shards_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    output = shards_dir / f"rank-{rank:03d}.arrow"
    stats_path = stats_dir / f"rank-{rank:03d}.json"
    if output.exists() and stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if stats.get("recipe_sha256") == recipe_hash and stats.get("seq_len") == seq_len:
            return stats
        raise RuntimeError(f"existing shard has mismatched recipe/config: {output}")

    stats: dict[str, Any] = {
        "rank": rank,
        "global_start": start,
        "global_end": end,
        "rows": 0,
        "dropped_rows": 0,
        "recipe_sha256": recipe_hash,
        "seq_len": seq_len,
        "max_prompt_tokens": max_prompt,
        "valid_tokens": 0,
        "target_tokens": 0,
        "full_tokens": 0,
        "prompt_truncated": 0,
        "target_truncated": 0,
        "original_prompt_over_4k": 0,
        "finish_length": 0,
        "finish_stop": 0,
        "answer_empty": 0,
        "reasoning_empty": 0,
        "incomplete_generation": 0,
    }
    schema = pa.schema(
        [
            ("input_ids", pa.list_(pa.int32())),
            ("labels", pa.list_(pa.int64())),
            ("source_id", pa.int64()),
        ]
    )
    tmp = output.with_suffix(".arrow.tmp")
    failed_path = stats_path.with_suffix(".failed.json")
    rows = load_rows_for_range(input_dir, start, end)

    pending: list[dict[str, Any]] = []
    with pa.OSFile(str(tmp), "wb") as sink, ipc.new_stream(sink, schema) as writer:
        for row in rows:
            source_id = int(row["source_id"])
            try:
                ids, labels, counters = encode(row, seq_len, max_prompt)
            except Exception as exc:
                stats["dropped_rows"] += 1
                write_json(
                    failed_path,
                    {
                        **stats,
                        "failed_source_id": source_id,
                        "error": str(exc),
                    },
                )
                raise
            pending.append({"input_ids": ids, "labels": labels, "source_id": source_id})
            stats["rows"] += 1
            for key, value in counters.items():
                stats[key] += value
            if len(pending) == 128:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
                pending.clear()
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=schema))

    if stats["rows"] != end - start:
        raise RuntimeError(f"rank {rank}: rows={stats['rows']} expected={end - start}")
    tmp.replace(output)
    write_json(stats_path, stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(INPUT_DIR))
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--tokenizer-dir", default=str(TOKENIZER))
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--max-prompt", type=int, default=MAX_PROMPT)
    parser.add_argument("--num-shards", type=int, default=NUM_SHARDS)
    parser.add_argument("--total-rows", type=int, default=TOTAL_ROWS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--mode", choices=("pilot", "data"), default="data")
    parser.add_argument("--pilot-rows-per-shard", type=int, default=32)
    parser.add_argument("--ranks", default="")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_root = Path(args.out_root)
    tokenizer_dir = Path(args.tokenizer_dir)
    if args.total_rows % args.num_shards != 0:
        raise ValueError("total_rows must divide evenly by num_shards")
    rows_per_shard = args.total_rows // args.num_shards
    ranks = parse_ranks(args.ranks, args.num_shards)

    cfg = {
        "input_dir": str(input_dir),
        "out_root": str(out_root),
        "mode": args.mode,
        "seq_len": args.seq_len,
        "max_prompt": args.max_prompt,
        "rows_per_shard": rows_per_shard,
        "pilot_rows_per_shard": args.pilot_rows_per_shard,
        "recipe_sha256": sha256_file(Path(__file__)),
    }
    print(
        json.dumps(
            {
                "mode": args.mode,
                "input_dir": str(input_dir),
                "out_root": str(out_root),
                "tokenizer_dir": str(tokenizer_dir),
                "seq_len": args.seq_len,
                "max_prompt": args.max_prompt,
                "num_shards": args.num_shards,
                "rows_per_shard": rows_per_shard,
                "ranks": ranks,
                "workers": args.workers,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(tokenizer_dir),),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(process_rank, (rank, cfg)) for rank in ranks]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                args.mode.upper(),
                result["rank"],
                "rows",
                result["rows"],
                "target_tokens",
                result["target_tokens"],
                "answer_empty",
                result["answer_empty"],
                "finish_length",
                result["finish_length"],
                flush=True,
            )

    total_keys = (
        "rows",
        "dropped_rows",
        "valid_tokens",
        "target_tokens",
        "full_tokens",
        "prompt_truncated",
        "target_truncated",
        "original_prompt_over_4k",
        "finish_length",
        "finish_stop",
        "answer_empty",
        "reasoning_empty",
        "incomplete_generation",
    )
    totals = {key: sum(int(row[key]) for row in results) for key in total_keys}
    expected_rows = len(ranks) * (
        args.pilot_rows_per_shard if args.mode == "pilot" else rows_per_shard
    )
    if totals["rows"] != expected_rows:
        raise RuntimeError(f"total rows={totals['rows']} expected={expected_rows}")
    if totals["dropped_rows"] != 0:
        raise RuntimeError(f"dropped_rows={totals['dropped_rows']}")

    status = "READY" if len(ranks) == args.num_shards else "PARTIAL_READY"
    report = {
        "status": status,
        "dataset": "K2-Horizon-7B-Uno OpenThoughts3 latest rollout",
        "source_rollout_dir": str(ROOT),
        "source_input_dir": str(input_dir),
        "tokenizer": str(tokenizer_dir),
        "tokenizer_sha256": sha256_file(tokenizer_dir / "tokenizer.json"),
        "template_sha256": sha256_file(tokenizer_dir / "chat_template.jinja"),
        "seq_len": args.seq_len,
        "max_prompt_tokens": args.max_prompt,
        "num_shards": args.num_shards,
        "rows_per_shard": rows_per_shard,
        "processed_ranks": ranks,
        "schema": "input_ids:list<int32>, labels:list<int64>, source_id:int64",
        "order": "source_id order partitioned into 64 contiguous DP shards",
        "assistant_target": (
            "reasoning is kept as assistant thinking target; answer/content is appended when present"
        ),
        "truncation": "prompt:first32+last3040 tokens if longer than3072; target:right truncate to total4096",
        "totals": totals,
        "shards": sorted(results, key=lambda row: row["rank"]),
    }
    ready_path = out_root / args.mode / "READY.json"
    write_json(ready_path, report)
    print(f"{args.mode.upper()}_READY {json.dumps(totals, ensure_ascii=False)}", flush=True)
    print(f"READY_JSON {ready_path}", flush=True)


if __name__ == "__main__":
    main()
