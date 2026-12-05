#!/usr/bin/env python3
"""Convert completed SGLang OT3 rollout JSONL into MoVA multi-span Arrow data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc
from transformers import AutoTokenizer


IGNORE_INDEX = -100


def _completion_text(row: Dict[str, object]) -> str:
    reasoning = str(row.get("reasoning") or "").strip()
    answer = str(row.get("answer") or "").strip()
    parts = [part for part in (reasoning, answer) if part]
    return "\n\n".join(parts)


def _messages(row: Dict[str, object]) -> List[Dict[str, str]]:
    raw = row.get("messages")
    messages: List[Dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip()
            content = str(item.get("content") or "")
            if role and content:
                messages.append({"role": role, "content": content})
    if messages:
        return messages
    prompt = str(row.get("prompt") or "")
    if not prompt:
        raise ValueError("row has neither messages nor prompt")
    return [{"role": "user", "content": prompt}]


def _encode_chat(tokenizer, messages: Sequence[Dict[str, str]], completion: str) -> Tuple[List[int], List[int]]:
    if getattr(tokenizer, "chat_template", None):
        prompt_ids = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=True,
        )
        prompt_ids = list(prompt_ids)
    else:
        rendered = []
        for message in messages:
            rendered.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
        rendered.append("<|im_start|>assistant\n")
        prompt_text = "".join(rendered)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        completion_ids.append(int(eos_id))
    full_ids = prompt_ids + completion_ids
    return full_ids, [IGNORE_INDEX] * len(prompt_ids) + completion_ids


def _assistant_preserving_window(
    input_ids: List[int], labels: List[int], limit: int
) -> Tuple[List[int], List[int], str]:
    target_positions = [idx for idx, value in enumerate(labels) if value != IGNORE_INDEX]
    if not target_positions:
        raise ValueError("row has no assistant target tokens")
    if len(input_ids) <= limit:
        return input_ids, labels, "short"
    if target_positions[0] < limit:
        window_ids = input_ids[:limit]
        window_labels = labels[:limit]
        if any(value != IGNORE_INDEX for value in window_labels):
            return window_ids, window_labels, "prefix"

    first_target = target_positions[0]
    target_end = first_target + 1
    while target_end < len(labels) and labels[target_end] != IGNORE_INDEX:
        target_end += 1
    if target_end - first_target >= limit:
        start = first_target
    else:
        start = max(0, target_end - limit)
    end = min(len(input_ids), start + limit)
    start = max(0, end - limit)
    return input_ids[start:end], labels[start:end], "assistant_shift"


class ArrowShardWriter:
    def __init__(self, output_dir: Path, rows_per_shard: int):
        self.output_dir = output_dir
        self.rows_per_shard = rows_per_shard
        self.shard_index = 0
        self.input_rows: List[List[int]] = []
        self.label_rows: List[List[int]] = []

    def add(self, input_ids: List[int], labels: List[int]) -> None:
        self.input_rows.append(input_ids)
        self.label_rows.append(labels)
        if len(self.input_rows) >= self.rows_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self.input_rows:
            return
        arrays = [
            pa.array(self.input_rows, type=pa.list_(pa.int32())),
            pa.array(self.label_rows, type=pa.list_(pa.int64())),
            pa.array([[1] * len(row) for row in self.input_rows], type=pa.list_(pa.int8())),
        ]
        batch = pa.RecordBatch.from_arrays(arrays, names=["input_ids", "labels", "attention_mask"])
        destination = self.output_dir / f"shard-{self.shard_index:06d}.arrow"
        temporary = destination.with_suffix(destination.suffix + f".tmp.{os.getpid()}")
        with temporary.open("wb") as handle:
            with ipc.new_stream(handle, batch.schema) as writer:
                writer.write_batch(batch)
        os.replace(temporary, destination)
        self.shard_index += 1
        self.input_rows.clear()
        self.label_rows.clear()


def _iter_jsonl(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_index, line in enumerate(handle):
                if line.strip():
                    yield path, line_index, json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        required=True,
    )
    parser.add_argument(
        "--output-root",
        required=True,
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
    )
    parser.add_argument("--seq-len", type=int, default=16384)
    parser.add_argument("--rows-per-shard", type=int, default=256)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument(
        "--window",
        choices=("truncate", "skip"),
        default="truncate",
        help="What to do with rows longer than --seq-len. 'truncate' keeps a"
        " prefix or an assistant_shift window (loses supervision); 'skip' drops"
        " the row entirely so no example is trained on truncated targets.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_dir = Path(args.source_dir).resolve()
    output_root = Path(args.output_root).resolve()
    active_dir = output_root / "active"
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source directory not found: {source_dir}")
    if active_dir.exists() and any(active_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"output active directory is not empty: {active_dir}")
    if args.overwrite and output_root.exists():
        for path in sorted(active_dir.glob("*.arrow")):
            path.unlink()
        for name in ("manifest.json", "COMPLETED"):
            path = output_root / name
            if path.exists():
                path.unlink()
    active_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        path for path in source_dir.glob("task-*.jsonl")
        if not path.name.endswith(".errors.jsonl")
    )
    if not paths:
        raise FileNotFoundError(f"no task-*.jsonl files under {source_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
        fix_mistral_regex=True,
    )
    writer = ArrowShardWriter(active_dir, args.rows_per_shard)
    stats: Dict[str, object] = {
        "format": "mova_input_aligned_arrow_from_sglang_rollouts_v1",
        "source_dir": str(source_dir),
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "seq_len": args.seq_len,
        "window_policy": args.window,
        "rows_per_shard": args.rows_per_shard,
        "files": [str(path) for path in paths],
        "rows_seen": 0,
        "rows_emitted": 0,
        "rows_skipped_empty_completion": 0,
        "rows_skipped_error": 0,
        "rows_skipped_over_length": 0,
        "input_tokens_emitted": 0,
        "target_tokens_emitted": 0,
        "short_rows": 0,
        "prefix_rows": 0,
        "assistant_shift_rows": 0,
        "finish_reasons": {},
    }

    for path, line_index, row in _iter_jsonl(paths):
        stats["rows_seen"] = int(stats["rows_seen"]) + 1
        finish_reason = str(row.get("finish_reason") or "")
        finish_reasons = stats["finish_reasons"]
        assert isinstance(finish_reasons, dict)
        finish_reasons[finish_reason] = int(finish_reasons.get(finish_reason, 0)) + 1
        completion = _completion_text(row)
        if not completion:
            stats["rows_skipped_empty_completion"] = int(stats["rows_skipped_empty_completion"]) + 1
            continue
        try:
            input_ids, labels = _encode_chat(tokenizer, _messages(row), completion)
            if args.window == "skip" and len(input_ids) > args.seq_len:
                # Drop rows that do not fit rather than training on a truncated
                # target. Truncation modes (prefix / assistant_shift) both lose
                # supervision: prefix cuts the answer tail, assistant_shift drops
                # the prompt entirely, which is context-free supervision.
                stats["rows_skipped_over_length"] = int(
                    stats.get("rows_skipped_over_length", 0)
                ) + 1
                continue
            input_ids, labels, mode = _assistant_preserving_window(input_ids, labels, args.seq_len)
        except Exception:
            stats["rows_skipped_error"] = int(stats["rows_skipped_error"]) + 1
            continue
        if len(input_ids) != len(labels) or not any(label != IGNORE_INDEX for label in labels):
            stats["rows_skipped_error"] = int(stats["rows_skipped_error"]) + 1
            continue
        for token, label in zip(input_ids, labels):
            if label != IGNORE_INDEX and token != label:
                raise ValueError(f"input/label mismatch at {path}:{line_index}")

        writer.add([int(x) for x in input_ids], [int(y) for y in labels])
        stats["rows_emitted"] = int(stats["rows_emitted"]) + 1
        stats["input_tokens_emitted"] = int(stats["input_tokens_emitted"]) + len(input_ids)
        stats["target_tokens_emitted"] = int(stats["target_tokens_emitted"]) + sum(
            1 for value in labels if value != IGNORE_INDEX
        )
        stats[f"{mode}_rows"] = int(stats[f"{mode}_rows"]) + 1
        if args.limit_rows and int(stats["rows_emitted"]) >= args.limit_rows:
            break

    writer.flush()
    stats["num_shards"] = writer.shard_index
    if int(stats["rows_emitted"]) == 0:
        raise RuntimeError(f"no rows emitted from {source_dir}")
    stats["avg_input_tokens"] = int(stats["input_tokens_emitted"]) / int(stats["rows_emitted"])
    stats["avg_target_tokens"] = int(stats["target_tokens_emitted"]) / int(stats["rows_emitted"])
    manifest = {
        **stats,
        "active_data_dir": str(active_dir),
        "trainer_entrypoint": "trainers/mova/train_mova_xllm_lora_sharded_multispan.py",
        "source_note": (
            "Prompt is encoded with the tokenizer chat template and add_generation_prompt; "
            "assistant target is appended directly as reasoning plus answer from SGLang rollout JSONL."
        ),
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output_root / "COMPLETED").write_text("ok\n")
    print(json.dumps(manifest, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
