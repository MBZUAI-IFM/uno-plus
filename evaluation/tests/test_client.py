import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.benchmarks import BenchmarkConfig
from evaluation.suite import format_prompt, prepare_suite
from evaluation.client import (
    SGLangSuiteSettings,
    _completions_url,
    _request_payload,
    _stable_request_seed,
    normalize_decode_stats,
    parse_completion_response,
    request_generation,
)


def make_settings(base_url: str, root: Path) -> SGLangSuiteSettings:
    return SGLangSuiteSettings(
        base_url=base_url,
        model="served-model",
        lora_path=None,
        tokenizer_path="tokenizer",
        results_root=root,
        run_name="smoke",
        benchmarks=("aime24",),
        data_root=None,
        num_samples=1,
        limit=1,
        max_concurrency=2,
        context_length=32768,
        reserve_tokens=60,
        completion_guard_tokens=1,
        global_max_tokens=None,
        temperature=1.0,
        top_k=50,
        top_p=0.95,
        seed=7,
        ignore_eos=False,
        stop_token_ids=None,
        request_timeout=10.0,
        max_retries=0,
        require_decode_stats=True,
        api_key=None,
        backend_revision="test-revision",
        method="eagle3-tree-v60",
        server_gpu_count=1,
        chat_template_overrides={"enable_thinking": True},
    )


class FakeResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def completion_response() -> FakeResponse:
    return FakeResponse(
        json.dumps(
            {
                "id": "request-1",
                "choices": [
                    {
                        "index": 0,
                        "text": "answer",
                        "finish_reason": "stop",
                        "meta_info": {
                            "decode_stats": {
                                "output_tokens": 9,
                                "emitted_tokens": 8,
                                "forwards": 3,
                                "tpf": 3.0,
                                "accepted_draft_tokens": 6,
                                "proposed_draft_tokens": 12,
                                "forward_scope": "target_verification",
                            }
                        },
                    }
                ],
                "usage": {"completion_tokens": 8},
            }
        ).encode()
    )


class SGLangSuiteTest(unittest.TestCase):
    def test_sglang_budget_includes_strict_context_guard(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "smoke.jsonl"
            data.write_text(
                json.dumps(
                    {
                        "id": 0,
                        "chat_input": [{"role": "user", "content": "question"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            settings = replace(
                make_settings("http://localhost:30000", root),
                benchmarks=("smoke",),
                limit=None,
                context_length=10,
                reserve_tokens=4,
            )
            config = BenchmarkConfig(
                name="smoke",
                task="smoke",
                expected_rows=1,
                data_path=data,
            )

            class Tokenizer:
                def apply_chat_template(self, messages, *, tokenize, **kwargs):
                    del messages, kwargs
                    return [1, 2, 3] if tokenize else "rendered"

            with patch.dict(
                "evaluation.suite.BENCHMARKS",
                {"smoke": config},
                clear=True,
            ):
                suite = prepare_suite(settings, Tokenizer())

        self.assertEqual(suite.jobs[0]["max_tokens"], 2)
        self.assertEqual(suite.jobs[0]["row"]["active_forward_reserve"], 4)
        self.assertEqual(suite.jobs[0]["row"]["completion_guard_tokens"], 1)

    def test_chat_template_override_is_applied_to_text_and_tokens(self):
        calls = []

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                calls.append((messages, kwargs))
                return [1, 2] if kwargs["tokenize"] else "rendered"

        config = BenchmarkConfig(
            name="smoke",
            task="smoke",
            expected_rows=1,
            data_path=Path("smoke.jsonl"),
            chat_template_kwargs={"reasoning_effort": "high"},
        )
        token_ids, rendered, _ = format_prompt(
            Tokenizer(),
            [{"role": "user", "content": "question"}],
            config,
            {"enable_thinking": False},
        )
        self.assertEqual(token_ids, [1, 2])
        self.assertEqual(rendered, "rendered")
        self.assertEqual(len(calls), 2)
        for _, kwargs in calls:
            self.assertEqual(kwargs["reasoning_effort"], "high")
            self.assertFalse(kwargs["enable_thinking"])

    def test_url_normalization(self):
        expected = "http://localhost:30000/v1/completions"
        self.assertEqual(_completions_url("http://localhost:30000"), expected)
        self.assertEqual(_completions_url("http://localhost:30000/v1"), expected)
        self.assertEqual(_completions_url(expected), expected)

    def test_stats_are_normalized_without_changing_semantics(self):
        normalized, raw = normalize_decode_stats(
            {
                "output_tokens": 9,
                "forwards": 3,
                "proposed_draft_tokens": 12,
            },
            require=True,
        )
        self.assertEqual(
            normalized,
            {"forwards": 3, "accepts": 9, "lookaheads": 0},
        )
        self.assertEqual(raw["proposed_draft_tokens"], 12)
        with self.assertRaisesRegex(ValueError, "per-sequence-statistics"):
            normalize_decode_stats(None, require=True)

    def test_response_parser_preserves_raw_counters(self):
        parsed = parse_completion_response(
            {
                "id": "request-1",
                "choices": [
                    {
                        "text": "answer",
                        "meta_info": {
                            "decode_stats": {"output_tokens": 9, "forwards": 3}
                        },
                    }
                ],
                "usage": {"completion_tokens": 8},
            },
            require_decode_stats=True,
        )
        self.assertEqual(parsed["stats"]["accepts"], 9)
        self.assertEqual(parsed["output_token_count"], 8)
        self.assertEqual(parsed["raw_sglang_decode_stats"]["forwards"], 3)

    def test_request_uses_token_ids_and_per_request_budget(self):
        with TemporaryDirectory() as temporary:
            settings = make_settings("http://server:30000", Path(temporary))
            job = {
                "benchmark": "aime24",
                "prompt_token_ids": [1, 2, 3],
                "max_tokens": 127,
                "row": {"id": "problem:sample0"},
            }
            with patch(
                "evaluation.client.urllib.request.urlopen",
                return_value=completion_response(),
            ) as urlopen:
                row = request_generation(settings, job)

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://server:30000/v1/completions")
        self.assertEqual(payload["prompt"], [1, 2, 3])
        self.assertEqual(payload["max_tokens"], 127)
        self.assertEqual(payload["top_k"], 50)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertEqual(payload["rid"], "aime24:problem:sample0")
        self.assertEqual(row["generation"], "answer")
        self.assertEqual(row["stats"]["accepts"] / row["stats"]["forwards"], 3)

    def test_request_selects_configured_lora(self):
        with TemporaryDirectory() as temporary:
            settings = replace(
                make_settings("http://localhost:30000", Path(temporary)),
                lora_path="idlm",
            )
            payload = _request_payload(
                settings,
                {
                    "benchmark": "aime24",
                    "prompt_token_ids": [1],
                    "max_tokens": 2,
                    "row": {"id": "0:sample0"},
                },
            )

        self.assertEqual(payload["lora_path"], "idlm")

    def test_request_seeds_are_stable_and_distinct(self):
        first = _stable_request_seed(7, "a:sample0")
        self.assertEqual(first, _stable_request_seed(7, "a:sample0"))
        self.assertNotEqual(first, _stable_request_seed(7, "a:sample1"))
        self.assertIsNone(_stable_request_seed(None, "a:sample0"))

        with TemporaryDirectory() as temporary:
            settings = make_settings("http://localhost:30000", Path(temporary))
            payload = _request_payload(
                settings,
                {
                    "benchmark": "aime24",
                    "prompt_token_ids": [1],
                    "max_tokens": 2,
                    "row": {"id": "a:sample0"},
                },
            )
        self.assertEqual(payload["seed"], first)

    def test_request_ids_are_unique_across_benchmarks(self):
        with TemporaryDirectory() as temporary:
            settings = make_settings("http://localhost:30000", Path(temporary))
            base_job = {
                "prompt_token_ids": [1],
                "max_tokens": 2,
                "row": {"id": "0:sample0"},
            }
            aime24 = _request_payload(
                settings,
                {**base_job, "benchmark": "aime24"},
            )
            aime25 = _request_payload(
                settings,
                {**base_job, "benchmark": "aime25"},
            )

        self.assertEqual(aime24["rid"], "aime24:0:sample0")
        self.assertEqual(aime25["rid"], "aime25:0:sample0")
        self.assertNotEqual(aime24["rid"], aime25["rid"])


if __name__ == "__main__":
    unittest.main()
