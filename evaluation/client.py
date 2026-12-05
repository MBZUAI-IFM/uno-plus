"""Run the canonical benchmark suite against an SGLang OpenAI server."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

from tqdm.auto import tqdm
from transformers import AutoTokenizer

from evaluation.benchmarks import BENCHMARKS, get_benchmark, list_benchmarks
from evaluation.context_budget import DEFAULT_CONTEXT_LENGTH
from evaluation.suite import (
    DECODE_STAT_KEYS,
    PreparedSuite,
    WriteStats,
    _aggregate_rows,
    _load_records,
    _sha256,
    _write_json,
    prepare_suite,
    write_or_validate_manifest,
)


MANIFEST_VERSION = 1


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


def _optional_bool(name: str) -> bool | None:
    if name not in os.environ or not os.environ[name].strip():
        return None
    return _env_bool(name)


def _optional_int(name: str) -> int | None:
    value = os.environ.get(name)
    return None if value is None or not value.strip() else int(value)


def _int_list(value: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in value.split(",") if item.strip())
    if not values:
        raise ValueError(f"Expected comma-separated integers, got {value!r}")
    return values


def _selected_benchmarks() -> tuple[str, ...]:
    raw = os.environ.get("NANO_SGLANG_BENCHMARKS", "").replace(",", " ")
    if not raw.strip():
        return list_benchmarks()
    names = tuple(get_benchmark(name).name for name in raw.split())
    if len(names) != len(set(names)):
        raise ValueError(f"NANO_SGLANG_BENCHMARKS contains duplicates: {names}")
    return names


def _completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/completions"
    if base.endswith("/v1/completions"):
        return base
    return f"{base}/v1/completions"


@dataclass(frozen=True)
class SGLangSuiteSettings:
    base_url: str  # one server, or several separated by commas (one pull worker group per server)
    model: str
    lora_path: str | None
    tokenizer_path: str
    results_root: Path
    run_name: str
    benchmarks: tuple[str, ...]
    data_root: Path | None
    num_samples: int
    limit: int | None
    max_concurrency: int
    context_length: int
    reserve_tokens: int
    completion_guard_tokens: int
    global_max_tokens: int | None
    temperature: float
    top_k: int | None
    top_p: float | None
    seed: int | None
    ignore_eos: bool
    stop_token_ids: tuple[int, ...] | None
    request_timeout: float
    max_retries: int
    require_decode_stats: bool
    api_key: str | None
    backend_revision: str | None
    method: str
    server_gpu_count: int
    chat_template_overrides: dict[str, Any]
    # "decode_stats": nano's per-sequence counters in choices[0].meta_info (needs the stats fork);
    # "official": derive them from official SGLang's sglext.spec_tokens_details.
    stats_source: str = "decode_stats"
    job_order: str = "lpt"  # "lpt": benchmarks expected to be longest first; "given": suite order
    # Directory of ``*.url`` files (one server URL per line). Servers, possibly on other nodes, write one
    # when they are ready; the runner starts pulling from every URL that appears while it runs.
    server_registry: str | None = None
    # Seconds to wait for a first server, and to wait for a replacement once every server is gone.
    wait_for_servers: float = 1800.0

    @classmethod
    def from_env(cls) -> "SGLangSuiteSettings":
        model = os.environ["NANO_SGLANG_MODEL"]
        chat_template_overrides = json.loads(
            os.environ.get("NANO_SGLANG_CHAT_TEMPLATE_KWARGS", "{}")
        )
        if not isinstance(chat_template_overrides, dict):
            raise ValueError("NANO_SGLANG_CHAT_TEMPLATE_KWARGS must be a JSON object")
        enable_thinking = _optional_bool("NANO_SGLANG_ENABLE_THINKING")
        if enable_thinking is not None:
            chat_template_overrides["enable_thinking"] = enable_thinking
        settings = cls(
            base_url=os.environ.get("NANO_SGLANG_BASE_URL", ""),
            model=model,
            lora_path=os.environ.get("NANO_SGLANG_LORA_PATH") or None,
            tokenizer_path=os.environ.get("NANO_SGLANG_TOKENIZER_PATH", model),
            results_root=Path(os.environ["NANO_SGLANG_RESULTS_ROOT"]),
            run_name=os.environ["NANO_SGLANG_RUN_NAME"],
            benchmarks=_selected_benchmarks(),
            data_root=(
                Path(os.environ["NANO_SGLANG_DATA_ROOT"])
                if os.environ.get("NANO_SGLANG_DATA_ROOT")
                else None
            ),
            num_samples=int(os.environ.get("NANO_SGLANG_NUM_SAMPLES", "1")),
            limit=_optional_int("NANO_SGLANG_LIMIT"),
            max_concurrency=int(
                os.environ.get("NANO_SGLANG_MAX_CONCURRENCY", "64")
            ),
            context_length=int(
                os.environ.get(
                    "NANO_SGLANG_CONTEXT_LENGTH", str(DEFAULT_CONTEXT_LENGTH)
                )
            ),
            reserve_tokens=int(os.environ.get("NANO_SGLANG_RESERVE_TOKENS", "0")),
            completion_guard_tokens=int(
                os.environ.get("NANO_SGLANG_COMPLETION_GUARD_TOKENS", "1")
            ),
            global_max_tokens=_optional_int("NANO_SGLANG_MAX_TOKENS"),
            temperature=float(os.environ.get("NANO_SGLANG_TEMPERATURE", "1.0")),
            top_k=(
                _optional_int("NANO_SGLANG_TOP_K")
                if "NANO_SGLANG_TOP_K" in os.environ
                else 50
            ),
            top_p=(
                float(os.environ["NANO_SGLANG_TOP_P"])
                if os.environ.get("NANO_SGLANG_TOP_P")
                else 0.95
            ),
            seed=_optional_int("NANO_SGLANG_SEED"),
            ignore_eos=_env_bool("NANO_SGLANG_IGNORE_EOS"),
            stop_token_ids=(
                _int_list(os.environ["NANO_SGLANG_STOP_TOKEN_IDS"])
                if os.environ.get("NANO_SGLANG_STOP_TOKEN_IDS")
                else None
            ),
            request_timeout=float(
                os.environ.get("NANO_SGLANG_REQUEST_TIMEOUT", "1800")
            ),
            max_retries=int(os.environ.get("NANO_SGLANG_MAX_RETRIES", "3")),
            require_decode_stats=_env_bool(
                "NANO_SGLANG_REQUIRE_DECODE_STATS", True
            ),
            api_key=os.environ.get("NANO_SGLANG_API_KEY") or None,
            backend_revision=os.environ.get("NANO_SGLANG_REVISION") or None,
            method=os.environ.get("NANO_SGLANG_METHOD", "speculative"),
            server_gpu_count=int(
                os.environ.get(
                    "NANO_SGLANG_SERVER_GPU_COUNT",
                    str(max(1, len([u for u in os.environ.get("NANO_SGLANG_BASE_URL", "").split(",") if u.strip()]))),
                )
            ),
            chat_template_overrides=chat_template_overrides,
            stats_source=os.environ.get("NANO_SGLANG_STATS_SOURCE", "decode_stats"),
            job_order=os.environ.get("NANO_SGLANG_JOB_ORDER", "lpt"),
            server_registry=os.environ.get("NANO_SGLANG_SERVER_REGISTRY") or None,
            wait_for_servers=float(os.environ.get("NANO_SGLANG_WAIT_FOR_SERVERS", "1800")),
        )
        settings.validate()
        return settings

    @property
    def run_dir(self) -> Path:
        return self.results_root / self.run_name

    @property
    def forward_reserve(self) -> int:
        return self.reserve_tokens

    @property
    def completions_urls(self) -> tuple[str, ...]:
        return tuple(
            _completions_url(url.strip()) for url in self.base_url.split(",") if url.strip()
        )

    @property
    def completions_url(self) -> str:
        return self.completions_urls[0]

    def discover_urls(self) -> tuple[str, ...]:
        """Static servers plus every URL currently registered in the registry directory."""
        urls = list(self.completions_urls)
        if self.server_registry is not None and Path(self.server_registry).is_dir():
            for entry in sorted(Path(self.server_registry).glob("*.url")):
                try:
                    lines = entry.read_text().split()
                except OSError:
                    continue  # being replaced or removed
                urls += [_completions_url(line) for line in lines if line.strip()]
        return tuple(dict.fromkeys(urls))

    def validate(self) -> None:
        if self.num_samples < 1:
            raise ValueError("NANO_SGLANG_NUM_SAMPLES must be positive")
        if self.limit is not None and self.limit < 1:
            raise ValueError("NANO_SGLANG_LIMIT must be positive")
        if self.max_concurrency < 1:
            raise ValueError("NANO_SGLANG_MAX_CONCURRENCY must be positive")
        if (
            self.context_length < 1
            or self.reserve_tokens < 0
            or self.completion_guard_tokens < 0
        ):
            raise ValueError("context length, reserve, and guard are invalid")
        if self.global_max_tokens is not None and self.global_max_tokens < 1:
            raise ValueError("NANO_SGLANG_MAX_TOKENS must be positive")
        if self.temperature < 0:
            raise ValueError("NANO_SGLANG_TEMPERATURE must be non-negative")
        if self.top_k is not None and self.top_k < 0:
            raise ValueError("NANO_SGLANG_TOP_K must be non-negative (0 disables top-k)")
        if not self.base_url.strip() and self.server_registry is None:
            raise ValueError("Set NANO_SGLANG_BASE_URL or NANO_SGLANG_SERVER_REGISTRY")
        if self.stats_source not in ("decode_stats", "official"):
            raise ValueError("NANO_SGLANG_STATS_SOURCE must be decode_stats or official")
        if self.job_order not in ("lpt", "given"):
            raise ValueError("NANO_SGLANG_JOB_ORDER must be lpt or given")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("NANO_SGLANG_TOP_P must be in (0, 1]")
        if self.request_timeout <= 0:
            raise ValueError("NANO_SGLANG_REQUEST_TIMEOUT must be positive")
        if self.max_retries < 0:
            raise ValueError("NANO_SGLANG_MAX_RETRIES must be non-negative")
        if self.server_gpu_count < 1:
            raise ValueError("NANO_SGLANG_SERVER_GPU_COUNT must be positive")


def _stable_request_seed(base_seed: int | None, output_id: str) -> int | None:
    if base_seed is None:
        return None
    digest = hashlib.sha256(f"{base_seed}:{output_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def normalize_decode_stats(
    decode_stats: Any,
    *,
    require: bool,
) -> tuple[dict[str, int], dict[str, Any] | None]:
    if decode_stats is None:
        if require:
            raise ValueError(
                "SGLang response is missing choices[0].meta_info.decode_stats; "
                "run the per-sequence-statistics SGLang fork"
            )
        return {key: 0 for key in DECODE_STAT_KEYS}, None
    if not isinstance(decode_stats, dict):
        raise ValueError("SGLang decode_stats must be an object")
    try:
        forwards = int(decode_stats["forwards"])
        output_tokens = int(decode_stats["output_tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "SGLang decode_stats needs integer forwards and output_tokens"
        ) from exc
    if forwards < 0 or output_tokens < 0:
        raise ValueError("SGLang decode_stats counters must be non-negative")
    return {
        "forwards": forwards,
        "accepts": output_tokens,
        # SGLang's proposed_draft_tokens is not the same counter as Nano's
        # lookahead forwards, so retain it only in raw_sglang_decode_stats.
        "lookaheads": 0,
    }, dict(decode_stats)


def official_decode_stats(
    response: dict[str, Any],
    output_tokens: int,
    *,
    method: str,
) -> dict[str, Any] | None:
    """Per-sequence counters from official SGLang (no stats fork needed).

    UNO runs two forwards per speculative cycle (draft, then verify), so
    ``forwards = 2 * spec_verify_ct``. Without speculation every token is one forward.
    """
    if method == "ar":
        return {"forwards": output_tokens, "output_tokens": output_tokens}
    details = (response.get("sglext") or {}).get("spec_tokens_details")
    if isinstance(details, list):
        details = details[0] if details else None
    if not isinstance(details, dict) or "spec_verify_ct" not in details:
        return None
    verify = int(details["spec_verify_ct"])
    return {
        "forwards": 2 * verify,
        "output_tokens": output_tokens,
        "spec_verify_ct": verify,
        "spec_accept_length": details.get("spec_accept_length"),
    }


def parse_completion_response(
    response: dict[str, Any],
    *,
    require_decode_stats: bool,
    stats_source: str = "decode_stats",
    method: str = "speculative",
) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("SGLang response must contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("text"), str):
        raise ValueError("SGLang completion choice is missing text")
    meta_info = choice.get("meta_info") or {}
    if not isinstance(meta_info, dict):
        raise ValueError("SGLang choice meta_info must be an object")
    usage = response.get("usage") or {}
    decode_stats = meta_info.get("decode_stats")
    if stats_source == "official":
        completion = usage.get("completion_tokens")
        if isinstance(completion, (int, float)):
            decode_stats = official_decode_stats(response, int(completion), method=method)
    stats, raw_stats = normalize_decode_stats(decode_stats, require=require_decode_stats)
    output_tokens = usage.get("completion_tokens")
    if output_tokens is None and raw_stats is not None:
        output_tokens = raw_stats.get("emitted_tokens")
    if not isinstance(output_tokens, (int, float)):
        raise ValueError("SGLang response is missing usage.completion_tokens")
    output_tokens = int(output_tokens)
    if output_tokens < 0:
        raise ValueError("completion token count must be non-negative")
    return {
        "generation": choice["text"],
        "output_token_count": output_tokens,
        "stats": stats,
        "raw_sglang_decode_stats": raw_stats,
        "finish_reason": choice.get("finish_reason"),
        "server_request_id": response.get("id"),
    }


def _request_payload(
    settings: SGLangSuiteSettings,
    job: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": settings.model,
        "prompt": job["prompt_token_ids"],
        "max_tokens": job["max_tokens"],
        "temperature": settings.temperature,
        "stream": False,
        "n": 1,
        # Row ids are only unique within a benchmark. SGLang requires request
        # ids to be unique across all in-flight requests in the pooled suite.
        "rid": f"{job['benchmark']}:{job['row']['id']}",
        "ignore_eos": settings.ignore_eos,
    }
    if settings.top_k is not None:
        payload["top_k"] = settings.top_k if settings.top_k > 0 else -1  # SGLang: -1 disables top-k
    if settings.stats_source == "official" and settings.method != "ar":
        payload["return_spec_tokens_details"] = True
    if settings.top_p is not None:
        payload["top_p"] = settings.top_p
    if settings.stop_token_ids is not None:
        payload["stop_token_ids"] = list(settings.stop_token_ids)
    if settings.lora_path is not None:
        payload["lora_path"] = settings.lora_path
    request_seed = _stable_request_seed(settings.seed, job["row"]["id"])
    if request_seed is not None:
        payload["seed"] = request_seed
    return payload


def request_generation(
    settings: SGLangSuiteSettings,
    job: dict[str, Any],
    url: str | None = None,
) -> dict[str, Any]:
    body = json.dumps(_request_payload(settings, job)).encode()
    headers = {"Content-Type": "application/json"}
    if settings.api_key is not None:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    request = urllib.request.Request(
        url or settings.completions_url,
        data=body,
        headers=headers,
        method="POST",
    )
    started_at = perf_counter()
    for attempt in range(settings.max_retries + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=settings.request_timeout,
            ) as handle:
                response = json.load(handle)
            parsed = parse_completion_response(
                response,
                require_decode_stats=settings.require_decode_stats,
                stats_source=settings.stats_source,
                method=settings.method,
            )
            return {
                **job["row"],
                **parsed,
                "request_elapsed_seconds": perf_counter() - started_at,
            }
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == settings.max_retries:
                raise RuntimeError(
                    f"SGLang request {job['row']['id']} failed with HTTP "
                    f"{exc.code}: {detail}"
                ) from exc
        except (TimeoutError, urllib.error.URLError):
            if attempt == settings.max_retries:
                raise
        time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def build_manifest(
    settings: SGLangSuiteSettings,
    suite: PreparedSuite,
) -> dict[str, Any]:
    return {
        "manifest_version": MANIFEST_VERSION,
        "backend": "sglang_openai_per_sequence",
        "model": settings.model,
        "lora_path": settings.lora_path,
        "tokenizer_path": settings.tokenizer_path,
        "backend_revision": settings.backend_revision,
        "method": settings.method,
        "benchmarks": [
            {
                "name": name,
                "task": BENCHMARKS[name].task,
                "data": str(suite.data_by_benchmark[name]),
                "data_sha256": _sha256(suite.data_by_benchmark[name]),
                "rows": suite.total_by_benchmark[name] // settings.num_samples,
                "instruction": BENCHMARKS[name].instruction,
                "chat_template_kwargs": {
                    **BENCHMARKS[name].chat_template_kwargs,
                    **settings.chat_template_overrides,
                },
                "parser": BENCHMARKS[name].parser,
            }
            for name in settings.benchmarks
        ],
        "num_samples": settings.num_samples,
        "limit": settings.limit,
        "context": {
            "length": settings.context_length,
            "active_forward_reserve": settings.reserve_tokens,
            "completion_guard_tokens": settings.completion_guard_tokens,
            "global_max_tokens": settings.global_max_tokens,
        },
        "server": {
            "max_concurrency": settings.max_concurrency,
            "gpu_count": settings.server_gpu_count,
            "require_decode_stats": settings.require_decode_stats,
        },
        "sampling": {
            "temperature": settings.temperature,
            "top_k": settings.top_k,
            "top_p": settings.top_p,
            "seed": settings.seed,
            "ignore_eos": settings.ignore_eos,
            "stop_token_ids": (
                list(settings.stop_token_ids)
                if settings.stop_token_ids is not None
                else None
            ),
        },
    }


def _open_outputs(suite: PreparedSuite) -> tuple[dict[str, Any], dict[str, Any]]:
    handles = {
        name: path.open("a", encoding="utf-8", buffering=1)
        for name, path in suite.output_by_benchmark.items()
    }
    bars = {
        name: tqdm(
            total=suite.total_by_benchmark[name],
            initial=suite.completed_by_benchmark[name],
            desc=name,
            unit="gen",
            position=position,
            leave=True,
        )
        for position, name in enumerate(suite.output_by_benchmark)
    }
    return handles, bars


# Benchmarks that usually generate the most tokens per request go first, so the short ones
# fill the tail and the servers finish together.
_LPT_RANK = (
    "aime24", "aime25", "aime26", "lcbv6", "gpqa", "gpqa_diamond", "math500",
    "mmlu_pro", "mbpp", "humaneval", "ifeval", "gsm8k", "mmlu", "arc_c",
)
MAX_JOB_ATTEMPTS = 3  # a request that failed on one server is retried on another
DEAD_SERVER_FAILURES = 3  # consecutive failed jobs after which a worker thread stops
DISCOVERY_SECONDS = 15.0  # how often the server registry directory is scanned


def order_jobs(jobs: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "given":
        return list(jobs)
    rank = {name: index for index, name in enumerate(_LPT_RANK)}
    return sorted(jobs, key=lambda job: rank.get(job["benchmark"], len(rank)))


def run_generation(
    settings: SGLangSuiteSettings,
    suite: PreparedSuite,
) -> WriteStats:
    """Pull-style generation: every server has ``max_concurrency`` worker threads that take the
    next job from one shared queue, so all benchmarks are pooled and the servers balance
    themselves (a server with free slots pulls more); each server batches continuously.

    Servers may join while the suite runs (new URLs in the registry directory) and may disappear (their
    workers stop after repeated failures and their jobs go back to the queue)."""
    handles, bars = _open_outputs(suite)
    written = WriteStats()

    def write_result(result: dict[str, Any]) -> None:
        benchmark = result["benchmark"]
        row = result["row"]
        handles[benchmark].write(json.dumps(row, ensure_ascii=False) + "\n")
        written.num_results += 1
        written.output_tokens += int(row.get("output_token_count", 0))
        bars[benchmark].update(1)

    jobs: queue.Queue = queue.Queue()
    results: queue.Queue = queue.Queue()
    finished = threading.Event()
    for job in order_jobs(suite.jobs, settings.job_order):
        jobs.put((job, 0))

    def worker(url: str) -> None:
        failures = 0
        while not finished.is_set():
            try:
                job, attempts = jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                row = request_generation(settings, job, url)
            except Exception as exc:  # noqa: BLE001 - reported to the coordinator
                failures += 1
                if attempts + 1 < MAX_JOB_ATTEMPTS:
                    jobs.put((job, attempts + 1))
                else:
                    results.put(("fail", job, exc, url))
                if failures >= DEAD_SERVER_FAILURES:
                    results.put(("dead", url, exc, url))
                    return
            else:
                failures = 0
                results.put(("ok", job, row, url))

    groups: dict[str, dict[str, Any]] = {}  # url -> {"start", "end", "alive"}

    def join(url: str) -> None:
        if url in groups:
            return
        groups[url] = {"start": perf_counter(), "end": None, "alive": settings.max_concurrency}
        print(f"server joined: {url}", flush=True)
        for _ in range(settings.max_concurrency):
            threading.Thread(target=worker, args=(url,), daemon=True).start()

    def alive_workers() -> int:
        return sum(group["alive"] for group in groups.values())

    last_discovery = 0.0
    waiting_since: float | None = perf_counter()
    try:
        for result in suite.immediate_results:
            write_result(result)
        remaining = len(suite.jobs)
        while remaining:
            now = perf_counter()
            if now - last_discovery >= DISCOVERY_SECONDS:
                last_discovery = now
                for url in settings.discover_urls():
                    join(url)
            if alive_workers() == 0:
                waiting_since = waiting_since if waiting_since is not None else now
                if now - waiting_since > settings.wait_for_servers:
                    raise RuntimeError(
                        f"No server is available (waited {settings.wait_for_servers:.0f}s); "
                        f"{remaining} generations are still queued"
                    )
            else:
                waiting_since = None
            try:
                kind, first, second, url = results.get(timeout=2.0)
            except queue.Empty:
                continue
            if kind == "ok":
                write_result({"benchmark": first["benchmark"], "row": second})
                written.by_server[url] = written.by_server.get(url, 0) + 1
                remaining -= 1
            elif kind == "fail":
                raise RuntimeError(
                    f"Job {first['benchmark']}:{first['row']['id']} failed on every attempt"
                ) from second
            else:
                group = groups[first]
                group["alive"] -= 1
                if group["alive"] == 0:
                    group["end"] = perf_counter()
                    print(f"server lost: {first}: {second}", flush=True)
    finally:
        finished.set()
        stop = perf_counter()
        written.servers_seen = len(groups)
        written.gpu_seconds = sum((g["end"] or stop) - g["start"] for g in groups.values())
        for handle in handles.values():
            handle.close()
        for bar in bars.values():
            bar.close()
    return written


def _gpu_seconds(settings: SGLangSuiteSettings, stats: WriteStats, elapsed_seconds: float) -> float:
    """Server-seconds spent; falls back to a fixed GPU count when the runner did not measure it."""
    return stats.gpu_seconds or elapsed_seconds * settings.server_gpu_count


def write_generation_summaries(
    settings: SGLangSuiteSettings,
    suite: PreparedSuite,
    manifest: dict[str, Any],
    *,
    elapsed_seconds: float,
    invocation_stats: WriteStats,
) -> None:
    all_rows: list[dict[str, Any]] = []
    benchmark_summaries = {}
    for name, path in suite.output_by_benchmark.items():
        rows = _load_records(path)
        aggregate = _aggregate_rows(rows)
        summary = {
            "benchmark": name,
            "task": BENCHMARKS[name].task,
            "model": settings.model,
            "tokenizer_path": settings.tokenizer_path,
            "backend": manifest["backend"],
            "backend_revision": settings.backend_revision,
            "method": settings.method,
            "data": str(suite.data_by_benchmark[name]),
            "output": str(path),
            "num_problems": suite.total_by_benchmark[name] // settings.num_samples,
            "num_samples_per_problem": settings.num_samples,
            **aggregate,
            "resolved_settings": {
                **manifest["context"],
                **manifest["server"],
                **manifest["sampling"],
            },
        }
        _write_json(path.with_name("generation_summary.json"), summary)
        benchmark_summaries[name] = summary
        all_rows.extend(rows)

    aggregate = _aggregate_rows(all_rows)
    suite_summary_path = settings.run_dir / "suite_generation_summary.json"
    previous_invocations: list[dict[str, Any]] = []
    if suite_summary_path.exists():
        previous = json.loads(suite_summary_path.read_text(encoding="utf-8"))
        previous_invocations = list(previous.get("invocations", []))
        if not previous_invocations and "invocation_elapsed_seconds" in previous:
            previous_invocations.append(
                {
                    "slurm_job_id": previous.get("slurm_job_id"),
                    "num_generations": previous.get("invocation_num_generations", 0),
                    "output_tokens": previous.get("invocation_output_tokens", 0),
                    "elapsed_seconds": previous["invocation_elapsed_seconds"],
                }
            )
    current_invocation = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "num_generations": invocation_stats.num_results,
        "output_tokens": invocation_stats.output_tokens,
        "elapsed_seconds": elapsed_seconds,
        "gpu_seconds": _gpu_seconds(settings, invocation_stats, elapsed_seconds),
        "servers_seen": invocation_stats.servers_seen,
        "generations_by_server": dict(invocation_stats.by_server),
        "server_endpoint": settings.base_url or settings.server_registry,
    }
    invocations = [*previous_invocations, current_invocation]
    generation_invocations = [
        invocation
        for invocation in invocations
        if int(invocation.get("num_generations", 0)) > 0
    ]
    generation_elapsed = sum(
        float(invocation["elapsed_seconds"])
        for invocation in generation_invocations
    )
    generation_output_tokens = sum(
        int(invocation["output_tokens"])
        for invocation in generation_invocations
    )
    generation_gpu_seconds = sum(
        float(invocation.get("gpu_seconds") or invocation["elapsed_seconds"] * settings.server_gpu_count)
        for invocation in generation_invocations
    )
    suite_summary = {
        "model": settings.model,
        "backend": manifest["backend"],
        "backend_revision": settings.backend_revision,
        "method": settings.method,
        "benchmarks": list(settings.benchmarks),
        "server_gpu_count": settings.server_gpu_count,
        **aggregate,
        "invocation_num_generations": invocation_stats.num_results,
        "invocation_output_tokens": invocation_stats.output_tokens,
        "invocation_elapsed_seconds": elapsed_seconds,
        "invocation_output_tokens_per_second": (
            invocation_stats.output_tokens / elapsed_seconds
            if elapsed_seconds
            else 0.0
        ),
        "invocation_output_tokens_per_second_per_gpu": (
            invocation_stats.output_tokens / _gpu_seconds(settings, invocation_stats, elapsed_seconds)
            if elapsed_seconds
            else 0.0
        ),
        "invocations": invocations,
        "generation_invocation_elapsed_seconds": generation_elapsed,
        "generation_invocation_output_tokens": generation_output_tokens,
        "generation_invocation_output_tokens_per_second": (
            generation_output_tokens / generation_elapsed
            if generation_elapsed
            else 0.0
        ),
        "generation_invocation_output_tokens_per_second_per_gpu": (
            generation_output_tokens / generation_gpu_seconds if generation_gpu_seconds else 0.0
        ),
        "server_endpoint": settings.base_url,
        "manifest": str(settings.run_dir / "run_manifest.json"),
        "benchmark_summaries": {
            name: str(settings.run_dir / name / "generation_summary.json")
            for name in benchmark_summaries
        },
    }
    _write_json(suite_summary_path, suite_summary)


def main() -> None:
    settings = SGLangSuiteSettings.from_env()
    tokenizer = AutoTokenizer.from_pretrained(
        settings.tokenizer_path,
        use_fast=True,
        trust_remote_code=True,
    )
    suite = prepare_suite(settings, tokenizer)
    manifest = build_manifest(settings, suite)
    manifest_path = write_or_validate_manifest(settings.run_dir, manifest)
    print(f"Resolved run manifest: {manifest_path}", flush=True)
    print(f"SGLang endpoints: {settings.base_url or settings.server_registry}", flush=True)
    for name in suite.output_by_benchmark:
        print(
            f"{name}: {suite.completed_by_benchmark[name]}/"
            f"{suite.total_by_benchmark[name]} complete",
            flush=True,
        )
    print(
        f"Queued {len(suite.jobs)} model generations and "
        f"{len(suite.immediate_results)} context failures",
        flush=True,
    )
    started_at = perf_counter()
    invocation_stats = run_generation(settings, suite)
    elapsed_seconds = perf_counter() - started_at
    write_generation_summaries(
        settings,
        suite,
        manifest,
        elapsed_seconds=elapsed_seconds,
        invocation_stats=invocation_stats,
    )
    print(f"Suite results: {settings.run_dir}", flush=True)


if __name__ == "__main__":
    main()
