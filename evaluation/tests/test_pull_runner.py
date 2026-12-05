"""Pull-style multi-server runner and official-SGLang statistics."""

import json
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from evaluation.suite import (
    _completed_ids,
    repair_truncated_tail,
    write_or_validate_manifest,
)
from evaluation.client import (
    _request_payload,
    official_decode_stats,
    order_jobs,
    parse_completion_response,
    run_generation,
)
from .test_client import make_settings


def uno_response(tokens=40, verify=10, details="dict"):
    spec = {"spec_verify_ct": verify, "spec_accept_length": tokens / verify}
    body = {
        "id": "r",
        "choices": [{"index": 0, "text": "x", "finish_reason": "stop", "meta_info": {}}],
        "usage": {"completion_tokens": tokens},
        "sglext": {"spec_tokens_details": spec if details == "dict" else [spec]},
    }
    return body


class OfficialStatsTest(unittest.TestCase):
    def test_uno_forwards_are_draft_plus_verify_per_cycle(self):
        for form in ("dict", "list"):
            parsed = parse_completion_response(
                uno_response(40, 10, form), require_decode_stats=True, stats_source="official"
            )
            self.assertEqual(parsed["stats"], {"forwards": 20, "accepts": 40, "lookaheads": 0})
            self.assertEqual(parsed["raw_sglang_decode_stats"]["spec_verify_ct"], 10)
            self.assertEqual(parsed["output_token_count"], 40)

    def test_autoregressive_is_one_forward_per_token(self):
        body = uno_response()
        del body["sglext"]
        parsed = parse_completion_response(
            body, require_decode_stats=True, stats_source="official", method="ar"
        )
        self.assertEqual(parsed["stats"]["forwards"], 40)

    def test_missing_speculative_details_fail_when_required(self):
        body = uno_response()
        del body["sglext"]
        with self.assertRaises(ValueError):
            parse_completion_response(body, require_decode_stats=True, stats_source="official")
        self.assertIsNone(official_decode_stats(body, 40, method="speculative"))

    def test_default_source_is_unchanged(self):
        body = uno_response()
        body["choices"][0]["meta_info"] = {"decode_stats": {"forwards": 3, "output_tokens": 9}}
        parsed = parse_completion_response(body, require_decode_stats=True)
        self.assertEqual(parsed["stats"]["forwards"], 3)


class PayloadTest(unittest.TestCase):
    def setUp(self):
        self.job = {
            "benchmark": "aime24",
            "row": {"id": "7"},
            "prompt_token_ids": [1, 2],
            "max_tokens": 16,
        }

    def test_top_k_zero_disables_top_k_and_official_requests_spec_details(self):
        settings = replace(make_settings("http://x", Path(".")), top_k=0, stats_source="official")
        payload = _request_payload(settings, self.job)
        self.assertEqual(payload["top_k"], -1)
        self.assertTrue(payload["return_spec_tokens_details"])

    def test_autoregressive_does_not_ask_for_spec_details(self):
        settings = replace(
            make_settings("http://x", Path(".")), stats_source="official", method="ar"
        )
        self.assertNotIn("return_spec_tokens_details", _request_payload(settings, self.job))

    def test_default_payload_has_no_spec_details(self):
        self.assertNotIn(
            "return_spec_tokens_details", _request_payload(make_settings("http://x", Path(".")), self.job)
        )


class JobOrderTest(unittest.TestCase):
    def test_longest_benchmarks_first_and_stable(self):
        jobs = [{"benchmark": b, "n": i} for i, b in enumerate(["gsm8k", "aime24", "gsm8k", "lcbv6", "aime24"])]
        ordered = order_jobs(jobs, "lpt")
        self.assertEqual([j["benchmark"] for j in ordered], ["aime24", "aime24", "lcbv6", "gsm8k", "gsm8k"])
        self.assertEqual([j["n"] for j in ordered if j["benchmark"] == "aime24"], [1, 4])
        self.assertEqual(order_jobs(jobs, "given"), jobs)


def fake_server(delay=0.0, fail=False, hits=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            if fail:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"down")
                return
            threading.Event().wait(delay)
            hits.append(request["rid"])
            body = json.dumps(uno_response(8, 2)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def suite_with(jobs, directory):
    outputs = {"aime24": Path(directory) / "aime24.jsonl", "gsm8k": Path(directory) / "gsm8k.jsonl"}
    total = {name: sum(j["benchmark"] == name for j in jobs) for name in outputs}
    return SimpleNamespace(
        jobs=jobs,
        immediate_results=[],
        output_by_benchmark=outputs,
        completed_by_benchmark={name: 0 for name in outputs},
        total_by_benchmark=total,
    )


class PullRunnerTest(unittest.TestCase):
    def jobs(self, n):
        return [
            {"benchmark": ["aime24", "gsm8k"][i % 2], "row": {"id": str(i)},
             "prompt_token_ids": [1], "max_tokens": 8}
            for i in range(n)
        ]

    def settings(self, urls, directory, **kw):
        return replace(
            make_settings(",".join(urls), Path(directory)),
            stats_source="official", max_concurrency=2, max_retries=0, **kw,
        )

    def test_every_job_runs_once_and_a_fast_server_pulls_more(self):
        hits_fast, hits_slow = [], []
        fast, slow = fake_server(0.0, hits=hits_fast), fake_server(0.15, hits=hits_slow)
        urls = [f"http://127.0.0.1:{s.server_address[1]}" for s in (fast, slow)]
        with TemporaryDirectory() as tmp:
            suite = suite_with(self.jobs(24), tmp)
            written = run_generation(self.settings(urls, tmp), suite)
            rows = [json.loads(l) for p in suite.output_by_benchmark.values() for l in p.open()]
        self.assertEqual(written.num_results, 24)
        self.assertEqual(sorted(r["id"] for r in rows), sorted(str(i) for i in range(24)))
        self.assertEqual(len(hits_fast) + len(hits_slow), 24)
        self.assertGreater(len(hits_fast), len(hits_slow))
        self.assertTrue(all(r["stats"]["forwards"] == 4 and r["stats"]["accepts"] == 8 for r in rows))
        for s in (fast, slow):
            s.shutdown()

    def test_jobs_of_a_failing_server_move_to_the_other_one(self):
        hits = []
        good, bad = fake_server(hits=hits), fake_server(fail=True)
        urls = [f"http://127.0.0.1:{s.server_address[1]}" for s in (good, bad)]
        with TemporaryDirectory() as tmp:
            suite = suite_with(self.jobs(12), tmp)
            written = run_generation(self.settings(urls, tmp), suite)
        self.assertEqual(written.num_results, 12)
        self.assertEqual(len(hits), 12)
        for s in (good, bad):
            s.shutdown()

    def test_all_servers_down_raises(self):
        bad = fake_server(fail=True)
        url = f"http://127.0.0.1:{bad.server_address[1]}"
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                run_generation(
                    self.settings([url], tmp, wait_for_servers=1.0), suite_with(self.jobs(6), tmp)
                )
        bad.shutdown()


class DiscoveryTest(PullRunnerTest):
    def test_servers_that_register_later_join_the_running_suite(self):
        hits_a, hits_b = [], []
        first, second = fake_server(0.1, hits=hits_a), fake_server(0.1, hits=hits_b)
        with TemporaryDirectory() as tmp, patch("evaluation.client.DISCOVERY_SECONDS", 0.2):
            registry = Path(tmp) / "servers"
            registry.mkdir()
            settings = replace(
                self.settings([], tmp, wait_for_servers=20.0), base_url="", server_registry=str(registry)
            )

            def register():
                time.sleep(0.5)  # no server exists when the suite starts
                (registry / "a.url").write_text(f"http://127.0.0.1:{first.server_address[1]}\n")
                time.sleep(1.0)  # a second node joins while jobs are running
                (registry / "b.url").write_text(f"http://127.0.0.1:{second.server_address[1]}\n")

            threading.Thread(target=register, daemon=True).start()
            suite = suite_with(self.jobs(60), tmp)
            written = run_generation(settings, suite)
        self.assertEqual(written.num_results, 60)
        self.assertEqual(written.servers_seen, 2)
        self.assertEqual(sum(written.by_server.values()), 60)
        self.assertGreater(len(hits_a), 0)
        self.assertGreater(len(hits_b), 0)
        self.assertGreater(written.gpu_seconds, 0)
        for s in (first, second):
            s.shutdown()

    def test_no_server_ever_registering_raises_after_the_wait(self):
        with TemporaryDirectory() as tmp:
            registry = Path(tmp) / "servers"
            registry.mkdir()
            settings = replace(
                self.settings([], tmp, wait_for_servers=1.0), base_url="", server_registry=str(registry)
            )
            with self.assertRaisesRegex(RuntimeError, "No server is available"):
                run_generation(settings, suite_with(self.jobs(4), tmp))


class ResumeTest(unittest.TestCase):
    def row(self, i):
        return json.dumps({"id": str(i), "generation": "x"})

    def test_cut_off_last_line_is_dropped_and_the_rest_kept(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.jsonl"
            path.write_text(self.row(0) + "\n" + self.row(1) + "\n" + self.row(2)[:-7])
            self.assertTrue(repair_truncated_tail(path))
            self.assertEqual(_completed_ids(path), {"0", "1"})
            self.assertTrue(path.read_text().endswith("\n"))

    def test_complete_last_line_without_newline_is_kept(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.jsonl"
            path.write_text(self.row(0) + "\n" + self.row(1))
            self.assertTrue(repair_truncated_tail(path))
            self.assertEqual(_completed_ids(path), {"0", "1"})
            path.open("a").write(self.row(2) + "\n")  # appending after the repair stays line-aligned
            self.assertEqual(_completed_ids(path), {"0", "1", "2"})

    def test_clean_empty_and_missing_files_are_untouched(self):
        with TemporaryDirectory() as tmp:
            clean, empty = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            clean.write_text(self.row(0) + "\n")
            empty.write_text("")
            self.assertFalse(repair_truncated_tail(clean))
            self.assertFalse(repair_truncated_tail(empty))
            self.assertFalse(repair_truncated_tail(Path(tmp) / "missing.jsonl"))
            self.assertEqual(_completed_ids(Path(tmp) / "missing.jsonl"), set())

    def test_corruption_in_the_middle_is_not_hidden(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.jsonl"
            path.write_text(self.row(0) + "\n{broken\n" + self.row(2) + "\n")
            repair_truncated_tail(path)
            with self.assertRaises(ValueError):
                _completed_ids(path)

    def test_duplicate_ids_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "generations.jsonl"
            path.write_text(self.row(0) + "\n" + self.row(0) + "\n")
            with self.assertRaises(ValueError):
                _completed_ids(path)


class ManifestResumeTest(unittest.TestCase):
    def manifest(self, **server):
        return {"model": "m", "sampling": {"temperature": 1.0}, "server": {"max_concurrency": 16, **server}}

    def test_resume_may_change_the_server_topology_and_records_it(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_or_validate_manifest(run, self.manifest(gpu_count=8))
            write_or_validate_manifest(run, self.manifest(gpu_count=24))
            saved = json.loads((run / "run_manifest.json").read_text())
            self.assertEqual(saved["server"]["gpu_count"], 24)
            self.assertEqual([h["gpu_count"] for h in saved["server_history"]], [8, 24])
            write_or_validate_manifest(run, self.manifest(gpu_count=24))  # same again: no new history entry
            self.assertEqual(len(json.loads((run / "run_manifest.json").read_text())["server_history"]), 2)

    def test_resume_with_different_sampling_is_refused(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_or_validate_manifest(run, self.manifest(gpu_count=8))
            changed = self.manifest(gpu_count=8)
            changed["sampling"]["temperature"] = 0.7
            with self.assertRaises(ValueError):
                write_or_validate_manifest(run, changed)


if __name__ == "__main__":
    unittest.main()
