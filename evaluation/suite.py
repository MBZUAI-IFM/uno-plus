"""Suite preparation and result helpers shared by the SGLang client.

Extracted from nano-vllm-uno `pull_suite.py` (Apache-2.0, drproduck/nano-vllm-uno @ e33fa62) without its engine/worker code.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from evaluation.benchmarks import BENCHMARKS, BenchmarkConfig, get_benchmark, list_benchmarks
from evaluation.context_budget import DEFAULT_CONTEXT_LENGTH, active_forward_reserve, resolve_completion_budget

# Per-sequence counters recorded for every generation (same keys as nano-vllm-uno's engine.sequence).
DECODE_STAT_KEYS = ("forwards", "accepts", "lookaheads")


ID_FIELDS = ("id", "problem_id", "index", "row")


ANSWER_FIELDS = ("ground_truth", "answer")


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _optional_int(name: str) -> int | None:
    value = os.environ.get(name)
    return None if value is None or not value.strip() else int(value)


def _int_list(value: str) -> list[int]:
    values = sorted({int(item) for item in value.split(",") if item.strip()})
    if not values or values[0] < 1:
        raise ValueError(f"Expected positive comma-separated integers, got {value!r}")
    return values


def _selected_benchmarks() -> tuple[str, ...]:
    raw = os.environ.get("NANO_BENCHMARKS", "").replace(",", " ")
    if not raw.strip():
        return list_benchmarks()
    names = tuple(get_benchmark(name).name for name in raw.split())
    if len(names) != len(set(names)):
        raise ValueError(f"NANO_BENCHMARKS contains duplicates: {names}")
    return names


@dataclass(frozen=True)
class SuiteSettings:
    model: str
    tokenizer_path: str
    gated_lora_path: str | None
    results_root: Path
    run_name: str
    benchmarks: tuple[str, ...]
    data_root: Path | None
    num_samples: int
    limit: int | None
    max_num_seqs: int
    context_length: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    global_max_tokens: int | None
    temperature: float
    top_k: int | None
    top_p: float | None
    diffusion_block_size: int
    tree_verify_size: int | None
    tree_candidate_top_k: int
    torch_compile: bool
    noise_mode: str
    noise_salt: int | None
    ignore_eos: bool
    mask_token_id: int | None
    stop_token_ids: tuple[int, ...] | None
    cuda_graph_block_sizes: tuple[int, ...]
    cuda_graph_batch_sizes: tuple[int, ...]
    save_token_ids: bool
    use_rectifier: bool = True

    @classmethod
    def from_env(cls) -> "SuiteSettings":
        model = os.environ["NANO_MODEL"]
        block_size = int(os.environ.get("NANO_DIFFUSION_BLOCK_SIZE", "16"))
        max_num_seqs = int(os.environ.get("NANO_MAX_NUM_SEQS", "4"))
        default_graph_batches = [size for size in (1, 2, 4) if size <= max_num_seqs]
        settings = cls(
            model=model,
            tokenizer_path=os.environ.get("NANO_TOKENIZER_PATH", model),
            gated_lora_path=os.environ.get("NANO_GATED_LORA_PATH") or None,
            results_root=Path(os.environ["NANO_RESULTS_ROOT"]),
            run_name=os.environ["NANO_RUN_NAME"],
            benchmarks=_selected_benchmarks(),
            data_root=(
                Path(os.environ["NANO_DATA_ROOT"])
                if os.environ.get("NANO_DATA_ROOT")
                else None
            ),
            num_samples=int(os.environ.get("NANO_NUM_SAMPLES", "1")),
            limit=_optional_int("NANO_LIMIT"),
            max_num_seqs=max_num_seqs,
            context_length=int(
                os.environ.get("NANO_CONTEXT_LENGTH", str(DEFAULT_CONTEXT_LENGTH))
            ),
            max_num_batched_tokens=int(
                os.environ.get(
                    "NANO_MAX_NUM_BATCHED_TOKENS",
                    str(DEFAULT_CONTEXT_LENGTH),
                )
            ),
            gpu_memory_utilization=float(
                os.environ.get("NANO_GPU_MEMORY_UTILIZATION", "0.90")
            ),
            global_max_tokens=_optional_int("NANO_MAX_TOKENS"),
            temperature=float(os.environ.get("NANO_TEMPERATURE", "1.0")),
            top_k=_optional_int("NANO_TOP_K") if "NANO_TOP_K" in os.environ else 50,
            top_p=(
                float(os.environ["NANO_TOP_P"])
                if os.environ.get("NANO_TOP_P")
                else 0.95
            ),
            diffusion_block_size=block_size,
            tree_verify_size=_optional_int("NANO_TREE_VERIFY_SIZE"),
            tree_candidate_top_k=int(
                os.environ.get("NANO_TREE_CANDIDATE_TOP_K", "16")
            ),
            torch_compile=_env_bool("NANO_TORCH_COMPILE"),
            use_rectifier=_env_bool("NANO_USE_RECTIFIER", True),
            noise_mode=os.environ.get("NANO_NOISE_MODE", "random_uniform"),
            noise_salt=_optional_int("NANO_NOISE_SALT"),
            ignore_eos=_env_bool("NANO_IGNORE_EOS"),
            mask_token_id=_optional_int("NANO_MASK_TOKEN_ID"),
            stop_token_ids=(
                tuple(_int_list(os.environ["NANO_STOP_TOKEN_IDS"]))
                if os.environ.get("NANO_STOP_TOKEN_IDS")
                else None
            ),
            cuda_graph_block_sizes=tuple(
                _int_list(
                    os.environ.get(
                        "NANO_CUDA_GRAPH_BLOCK_SIZES",
                        f"1,{block_size}",
                    )
                )
            ),
            cuda_graph_batch_sizes=tuple(
                _int_list(
                    os.environ.get(
                        "NANO_CUDA_GRAPH_BATCH_SIZES",
                        ",".join(map(str, default_graph_batches)),
                    )
                )
            ),
            save_token_ids=_env_bool("NANO_SAVE_TOKEN_IDS"),
        )
        settings.validate()
        return settings

    @property
    def run_dir(self) -> Path:
        return self.results_root / self.run_name

    @property
    def forward_reserve(self) -> int:
        return active_forward_reserve(
            self.diffusion_block_size,
            self.tree_verify_size,
        )

    def validate(self) -> None:
        if self.num_samples < 1:
            raise ValueError("NANO_NUM_SAMPLES must be positive")
        if self.limit is not None and self.limit < 1:
            raise ValueError("NANO_LIMIT must be positive")
        if self.max_num_seqs < 1:
            raise ValueError("NANO_MAX_NUM_SEQS must be positive")
        if self.context_length < 1:
            raise ValueError("NANO_CONTEXT_LENGTH must be positive")
        if self.max_num_batched_tokens < 1:
            raise ValueError("NANO_MAX_NUM_BATCHED_TOKENS must be positive")
        if self.torch_compile and self.tree_verify_size is not None:
            raise ValueError("Tree verification requires NANO_TORCH_COMPILE=0")


@dataclass
class PreparedSuite:
    jobs: list[dict[str, Any]]
    immediate_results: list[dict[str, Any]]
    output_by_benchmark: dict[str, Path]
    total_by_benchmark: dict[str, int]
    completed_by_benchmark: dict[str, int]
    data_by_benchmark: dict[str, Path]

    @property
    def missing_count(self) -> int:
        return len(self.jobs) + len(self.immediate_results)


@dataclass
class WriteStats:
    num_results: int = 0
    output_tokens: int = 0
    # Filled by the pull-style runner: server-seconds (one server = one GPU), servers that took part
    # and how many generations each completed.
    gpu_seconds: float = 0.0
    servers_seen: int = 0
    by_server: dict[str, int] = field(default_factory=dict)


def repair_truncated_tail(path: Path) -> bool:
    """Make a generations file safe to resume after the writer was killed mid-line.

    A last line without a newline that is not valid JSON is cut off; a complete last line that only lacks
    its newline gets one. Anything malformed earlier in the file is left alone (the loader reports it).
    Returns True if the file was changed.
    """
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb+") as handle:
        data = handle.read()
        if data.endswith(b"\n"):
            return False
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
        except ValueError:
            handle.truncate(cut)
            return True
        handle.seek(0, 2)
        handle.write(b"\n")
        return True


def _first_field(record: dict[str, Any], names: tuple[str, ...]) -> Any | None:
    for name in names:
        if record.get(name) is not None:
            return record[name]
    return None


def _load_records(
    path: Path,
    limit: int | None = None,
    *,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(row)
            if limit is not None and len(records) >= limit:
                break
    if not records and not allow_empty:
        raise ValueError(f"No records found in {path}")
    return records


def _completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    repair_truncated_tail(path)
    ids: set[str] = set()
    for row in _load_records(path, allow_empty=True):
        output_id = str(row["id"])
        if output_id in ids:
            raise ValueError(f"Duplicate generation id {output_id!r} in {path}")
        ids.add(output_id)
    return ids


def _data_path(config: BenchmarkConfig, data_root: Path | None) -> Path:
    return config.data_path if data_root is None else data_root / config.data_path.name


def format_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    config: BenchmarkConfig,
    chat_template_overrides: dict[str, Any] | None = None,
) -> tuple[list[int], str, list[dict[str, Any]]]:
    messages = [dict(message) for message in messages]
    # BBQ templates require a thinking field for assistant few-shot examples.
    if "Assistant message is missing a thinking field" in str(getattr(tokenizer, "chat_template", "")):
        for message in messages:
            if message.get("role") == "assistant" and not any(
                key in message for key in ("think", "think_fast", "think_faster", "reasoning", "reasoning_content")
            ):
                message["reasoning_content"] = ""
    system_message = next(
        (message for message in messages if message.get("role") == "system"),
        None,
    )
    if config.instruction:
        if system_message is None:
            messages.insert(0, {"role": "system", "content": config.instruction})
        elif config.instruction not in system_message["content"]:
            existing = system_message["content"].strip()
            system_message["content"] = (
                f"{config.instruction}\n\n{existing}"
                if existing
                else config.instruction
            )
    chat_template_kwargs = {
        **config.chat_template_kwargs,
        **(chat_template_overrides or {}),
    }
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **chat_template_kwargs,
    )
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        **chat_template_kwargs,
    )
    return list(token_ids), str(rendered), messages


def prepare_suite(settings: SuiteSettings, tokenizer: Any) -> PreparedSuite:
    jobs: list[dict[str, Any]] = []
    immediate_results: list[dict[str, Any]] = []
    output_by_benchmark = {}
    total_by_benchmark = {}
    completed_by_benchmark = {}
    data_by_benchmark = {}

    for benchmark_name in settings.benchmarks:
        config = BENCHMARKS[benchmark_name]
        data_path = _data_path(config, settings.data_root)
        records = _load_records(data_path, settings.limit)
        # NANO_SGLANG_ALLOW_SUBSET=1: a data root with a subset of a benchmark (core_eval_lite mmlu_pro)
        if settings.limit is None and len(records) != config.expected_rows and not os.environ.get("NANO_SGLANG_ALLOW_SUBSET"):
            raise ValueError(
                f"{config.name} expects {config.expected_rows} rows, but "
                f"{data_path} contains {len(records)}"
            )
        output = settings.run_dir / config.name / "generations.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        completed_ids = _completed_ids(output)
        expected_ids: set[str] = set()
        output_by_benchmark[config.name] = output
        data_by_benchmark[config.name] = data_path
        total_by_benchmark[config.name] = len(records) * settings.num_samples

        for record_index, record in enumerate(records):
            messages = record.get("chat_input")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{data_path}: row {record_index} needs chat_input")
            prompt_ids, rendered, chat_input = format_prompt(
                tokenizer,
                messages,
                config,
                getattr(settings, "chat_template_overrides", None),
            )
            source_row = _first_field(record, ID_FIELDS)
            if source_row is None:
                source_row = record_index
            ground_truth = _first_field(record, ANSWER_FIELDS)
            completion_guard_tokens = int(
                getattr(settings, "completion_guard_tokens", 0)
            )
            resolved_max_tokens = resolve_completion_budget(
                prompt_tokens=len(prompt_ids),
                context_length=settings.context_length,
                reserve_tokens=(
                    settings.forward_reserve + completion_guard_tokens
                ),
                global_max_tokens=settings.global_max_tokens,
            )
            for sample_index in range(settings.num_samples):
                output_id = f"{source_row}:sample{sample_index}"
                if output_id in expected_ids:
                    raise ValueError(f"Duplicate expected id {output_id!r} in {data_path}")
                expected_ids.add(output_id)
                if output_id in completed_ids:
                    continue
                row = {
                    "id": output_id,
                    "source_row": source_row,
                    "sample_index": sample_index,
                    "problem": rendered,
                    "rendered_prompt": rendered,
                    "chat_input": chat_input,
                    "ground_truth": ground_truth,
                    "prompt_token_count": len(prompt_ids),
                    "context_length": settings.context_length,
                    "active_forward_reserve": settings.forward_reserve,
                    "completion_guard_tokens": completion_guard_tokens,
                    "resolved_max_tokens": resolved_max_tokens,
                }
                if record.get("completion_input") is not None:
                    row["completion_input"] = record["completion_input"]
                if resolved_max_tokens == 0:
                    immediate_results.append(
                        {
                            "benchmark": config.name,
                            "row": {
                                **row,
                                "generation": "",
                                "output_token_count": 0,
                                "stats": {key: 0 for key in DECODE_STAT_KEYS},
                                "error_type": "context_length_exceeded",
                            },
                        }
                    )
                else:
                    jobs.append(
                        {
                            "benchmark": config.name,
                            "prompt_token_ids": prompt_ids,
                            "max_tokens": resolved_max_tokens,
                            "row": row,
                        }
                    )

        unexpected = completed_ids - expected_ids
        if unexpected:
            example = sorted(unexpected)[:3]
            raise ValueError(f"{output} contains IDs outside this run: {example}")
        completed_by_benchmark[config.name] = len(completed_ids)

    return PreparedSuite(
        jobs=jobs,
        immediate_results=immediate_results,
        output_by_benchmark=output_by_benchmark,
        total_by_benchmark=total_by_benchmark,
        completed_by_benchmark=completed_by_benchmark,
        data_by_benchmark=data_by_benchmark,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_or_validate_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    path = run_dir / "run_manifest.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        # The server topology (concurrency, GPU count) does not change results, so a run may be resumed on
        # a different number of servers; everything else must match.
        ignored = ("server", "server_history")
        if {k: v for k, v in existing.items() if k not in ignored} != {
            k: v for k, v in manifest.items() if k not in ignored
        }:
            raise ValueError(
                f"Refusing incompatible resume in {run_dir}; resolved settings "
                "differ from run_manifest.json"
            )
        history = list(existing.get("server_history", [existing.get("server")]))
        if manifest.get("server") != history[-1]:
            history.append(manifest.get("server"))
            existing["server"], existing["server_history"] = manifest.get("server"), history
            _write_json(path, existing)
        return path
    if any(run_dir.glob("*/generations.jsonl")):
        raise ValueError(
            f"Refusing to resume {run_dir}: generations exist without a run manifest"
        )
    _write_json(path, manifest)
    return path


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stats = {key: 0 for key in DECODE_STAT_KEYS}
    sequence_tpfs = []
    total_output_tokens = 0
    context_failures = 0
    request_seconds = 0.0
    for row in rows:
        row_stats = row.get("stats") or {}
        for key in DECODE_STAT_KEYS:
            stats[key] += int(row_stats.get(key, 0))
        forwards = int(row_stats.get("forwards", 0))
        if forwards:
            sequence_tpfs.append(int(row_stats.get("accepts", 0)) / forwards)
        total_output_tokens += int(row.get("output_token_count", 0))
        context_failures += row.get("error_type") == "context_length_exceeded"
        request_seconds += float(row.get("request_elapsed_seconds", 0.0))
    return {
        "num_generations": len(rows),
        "num_context_length_failures": context_failures,
        "total_output_tokens": total_output_tokens,
        "decoder_stats": stats,
        "decoder_tokens_per_sequence_forward": (
            stats["accepts"] / stats["forwards"] if stats["forwards"] else 0.0
        ),
        "forward_weighted_mean_sequence_tpf": (
            stats["accepts"] / stats["forwards"] if stats["forwards"] else 0.0
        ),
        "unweighted_mean_sequence_tpf": (
            sum(sequence_tpfs) / len(sequence_tpfs) if sequence_tpfs else 0.0
        ),
        "num_sequences_with_decoder_forwards": len(sequence_tpfs),
        "sum_request_elapsed_seconds": request_seconds,
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
