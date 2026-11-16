"""Offline tests: fake HTTP streams and mocked calls, never study model inference."""

from __future__ import annotations

import concurrent.futures
import io
import json
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from soap_data.generation import DEFAULT_CONCURRENCY
from soap_data.inference_plan import prepare_inference, request_counts
from soap_data.inference_progress import JournalProgress
from soap_data.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from soap_data.rq1 import _call_chat, _measure_stage, run_rq1
from soap_data.telemetry import (
    RequestLog,
    configure_endpoint_limit,
    request_chat,
    request_context,
    tokenizer_guard,
)


class FakeResponse(io.BytesIO):
    status = 200

    def __init__(self, body: bytes):
        super().__init__(body)
        self.headers = {"Content-Type": "text/event-stream", "X-Request-Id": "server-id"}


def stream_response(finish="stop", done=True):
    events = [
        {
            "id": "response-id",
            "model": "test",
            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
        },
        {"choices": [{"index": 0, "delta": {"content": "S: "}}]},
        {"choices": [{"index": 0, "delta": {"content": "Test note"}, "finish_reason": finish}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 4,
                "total_tokens": 24,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ]
    body = b"".join(("data: " + json.dumps(event) + "\n\n").encode() for event in events)
    return FakeResponse(body + (b"data: [DONE]\n\n" if done else b""))


class RequestTelemetryTests(unittest.TestCase):
    def test_higher_limit_retry_is_scoped_durable_and_preserves_other_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            config = {"max_tokens": 4096, "max_model_len": 32768}
            log = RequestLog(path, config)
            with self.assertRaisesRegex(ValueError, "recorded truncated"):
                log.approve_output_limit_retry("missing", 8192)
            log.complete("saved", {"text": "preserved"})
            with self.assertRaisesRegex(ValueError, "completed generation"):
                log.approve_output_limit_retry("saved", 8192)
            log.append(
                {
                    "event": "http_attempt_finished",
                    "operation_id": "truncated",
                    "example_id": "aci_bench:test",
                    "error": "Incomplete completion: finish_reason=length",
                }
            )
            log.approve_output_limit_retry("truncated", 8192)
            with self.assertRaisesRegex(ValueError, "must increase"):
                log.approve_output_limit_retry("truncated", 4096)
            log.close()
            log = RequestLog(path, config, resume=True)
            self.assertEqual(log.cached("saved")["text"], "preserved")
            self.assertEqual(log.output_token_limit_overrides, {"truncated": 8192})
            with patch(
                "soap_data.telemetry.urllib.request.urlopen",
                side_effect=[stream_response(), stream_response()],
            ) as http:
                for operation, expected in (("truncated", 8192), ("other", 4096)):
                    with request_context({"log": log, "operation_id": operation}):
                        result = _call_chat(
                            base_url="http://fake/v1",
                            model="test",
                            messages=[{"role": "user", "content": "test"}],
                            temperature=0.8,
                            max_tokens=4096,
                            seed=282,
                            timeout=1,
                            api_key_env="UNSET_TEST_KEY",
                            local=True,
                        )
                    self.assertEqual(result["request_parameters"]["max_tokens"], expected)
                    sent = json.loads(http.call_args.args[0].data)
                    self.assertEqual(sent["max_tokens"], expected)
                    self.assertEqual(sent["seed"], 282)
                    self.assertEqual(sent["temperature"], 0.8)
            log.close()

    def test_concurrent_tokenizer_initialization_is_serialized(self):
        state = {"active": 0, "maximum": 0}
        lock = threading.Lock()

        def load(*args, **kwargs):
            with lock:
                state["active"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
            time.sleep(0.01)
            with lock:
                state["active"] -= 1
            return Mock()

        fake = types.SimpleNamespace(AutoTokenizer=Mock())
        fake.AutoTokenizer.from_pretrained.side_effect = load
        with patch.dict("sys.modules", {"transformers": fake}):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                guards = list(
                    executor.map(lambda _: tokenizer_guard(Path("/cached"), 16384), range(4))
                )
        self.assertEqual(len(guards), 4)
        self.assertEqual(state["maximum"], 1)

    def test_progress_deduplicates_checkpoint_updates_and_estimates_remaining_time(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            now = datetime.now(timezone.utc)
            rows = [
                {
                    "event": "http_attempt_started",
                    "attempt_id": "a1",
                    "logged_at_utc": (now - timedelta(seconds=60)).isoformat(),
                }
            ]
            rows += [
                {"event": "operation_completed", "operation_id": str(i)}
                for i in range(8)
                for _ in range(2)
            ]
            write_jsonl(path, rows)
            tracker = JournalProgress(path, 16)
            progress = tracker.read(now)
            self.assertEqual(progress["done"], 8)
            self.assertAlmostEqual(progress["eta_seconds"], 60)
            self.assertEqual(tracker.read(now)["done"], 8)

    def test_resume_eta_excludes_cached_work_and_previous_run_time(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            now = datetime.now(timezone.utc)
            launch = now - timedelta(seconds=90)
            old = (now - timedelta(days=5)).isoformat()
            fresh = (now - timedelta(seconds=60)).isoformat()
            rows = [{"event": "http_attempt_started", "attempt_id": "old", "logged_at_utc": old}]
            rows += [
                {"event": "operation_completed", "operation_id": str(i), "logged_at_utc": old}
                for i in range(100)
            ]
            rows.append(
                {"event": "http_attempt_abandoned", "attempt_id": "old", "logged_at_utc": old}
            )
            write_jsonl(path, rows)
            tracker = JournalProgress(path, 116, rate_since=launch)
            initial = tracker.read(now)
            self.assertEqual(initial["cached_at_launch"], 100)
            self.assertEqual(initial["in_flight"], 0)
            self.assertIsNone(initial["eta_seconds"])
            # A new checkpoint for an old operation must not inflate throughput.
            rows += [{"event": "http_attempt_started", "attempt_id": "new", "logged_at_utc": fresh}]
            rows += [
                {"event": "operation_completed", "operation_id": str(i), "logged_at_utc": fresh}
                for i in [0, *range(100, 108)]
                for _ in range(2)
            ]
            write_jsonl(path, rows)
            progress = tracker.read(now)
            self.assertEqual(progress["done"], 108)
            self.assertEqual(progress["cached_at_launch"], 100)
            self.assertEqual(progress["completed_this_launch"], 8)
            self.assertAlmostEqual(progress["requests_per_minute"], 8)
            self.assertAlmostEqual(progress["eta_seconds"], 60)

    def test_retry_attempts_and_unknown_billed_usage_are_logged(self):
        with tempfile.TemporaryDirectory() as temp:
            log = RequestLog(Path(temp) / "requests.jsonl", {})
            error = urllib.error.HTTPError("http://fake", 429, "rate limit", {}, io.BytesIO())
            with (
                patch(
                    "soap_data.telemetry.urllib.request.urlopen",
                    side_effect=[error, stream_response()],
                ) as http,
                patch("soap_data.telemetry.time.sleep"),
            ):
                result = request_chat(
                    "http://fake/v1/chat/completions",
                    payload={},
                    timeout=1,
                    retries=1,
                    context={"log": log},
                )
            self.assertEqual(http.call_count, 2)
            self.assertEqual(result["_telemetry"]["retry_count"], 1)
            summary = log.summary()
            self.assertEqual(summary["http_attempts_started"], 2)
            self.assertEqual(summary["attempts_with_unknown_usage"], 1)
            self.assertEqual(summary["known_physical_token_usage"]["output_tokens"], 4)
            log.close()

    def test_incomplete_stream_is_rejected(self):
        with patch(
            "soap_data.telemetry.urllib.request.urlopen", return_value=stream_response(done=False)
        ):
            with self.assertRaisesRegex(RuntimeError, "completion marker"):
                request_chat("http://fake/v1/chat/completions", payload={}, timeout=1, retries=0)

    def test_http200_provider_error_is_retried_and_partial_billed_usage_retained(self):
        bad = FakeResponse(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "{partial"},
                            "finish_reason": "error",
                            "error": {"code": 502, "message": "Network connection lost."},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2},
                }
            ).encode()
        )
        bad.headers["Content-Type"] = "application/json"
        with tempfile.TemporaryDirectory() as temp:
            log = RequestLog(Path(temp) / "requests.jsonl", {})
            with (
                patch(
                    "soap_data.telemetry.urllib.request.urlopen",
                    side_effect=[bad, stream_response()],
                ),
                patch("soap_data.telemetry.time.sleep"),
            ):
                response = request_chat(
                    "http://fake/v1/chat/completions",
                    payload={},
                    timeout=1,
                    retries=1,
                    context={"log": log},
                )
            self.assertEqual(response["_telemetry"]["retry_count"], 1)
            attempts = [r for r in read_jsonl(log.path) if r["event"] == "http_attempt_finished"]
            self.assertEqual([r["status"] for r in attempts], ["error", "success"])
            self.assertIn("code=502", attempts[0]["error"])
            self.assertEqual(log.summary()["known_physical_token_usage"]["output_tokens"], 6)
            log.close()

    def test_corrupted_checkpoint_is_not_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            log = RequestLog(path, {})
            log.complete("r1", {"text": "original"})
            log.close()
            rows = read_jsonl(path)
            rows[-1]["result"]["text"] = "changed"
            write_jsonl(path, rows)
            with self.assertRaisesRegex(ValueError, "checksum"):
                RequestLog(path, {}, resume=True)

    def test_stream_records_individual_timings_usage_and_no_credentials(self):
        with tempfile.TemporaryDirectory() as temp:
            log = RequestLog(
                Path(temp) / "requests.jsonl", {"generator_base_url": "http://fake/v1"}
            )
            with (
                patch("soap_data.telemetry.urllib.request.urlopen", return_value=stream_response()),
                patch.dict("os.environ", {"FAKE_API_KEY": "credential-must-not-be-logged"}),
            ):
                result = request_chat(
                    "http://fake/v1/chat/completions",
                    payload={"model": "test", "messages": [], "stream": True},
                    timeout=10,
                    retries=0,
                    api_key_env="FAKE_API_KEY",
                    context={"log": log, "operation_id": "r1", "stage": "draft"},
                )
            self.assertEqual(result["choices"][0]["message"]["content"], "S: Test note")
            trace = result["_telemetry"]
            self.assertEqual(trace["usage"], {"input_tokens": 20, "output_tokens": 4})
            self.assertEqual(trace["content_chunk_count"], 2)
            self.assertIsNotNone(trace["time_to_first_content_seconds"])
            self.assertEqual(trace["attempts"][0]["server_request_id"], "server-id")
            summary = log.summary()
            self.assertEqual(summary["known_physical_token_usage"]["cached_input_tokens"], 3)
            self.assertNotIn("credential-must-not-be-logged", log.path.read_text())
            log.close()

    def test_truncation_is_logged_with_tokens_and_not_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            log = RequestLog(Path(temp) / "requests.jsonl", {})
            with patch(
                "soap_data.telemetry.urllib.request.urlopen", return_value=stream_response("length")
            ):
                with self.assertRaisesRegex(RuntimeError, "Incomplete completion"):
                    request_chat(
                        "http://fake/v1/chat/completions",
                        payload={},
                        timeout=1,
                        retries=0,
                        context={"log": log},
                    )
            finished = read_jsonl(log.path)[-1]
            self.assertEqual(finished["status"], "error")
            self.assertEqual(finished["usage_raw"]["completion_tokens"], 4)
            self.assertEqual(log.completed, {})
            log.close()

    def test_log_resume_is_explicit_and_configuration_locked(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "requests.jsonl"
            log = RequestLog(path, {"temperature": 0.8})
            log.complete("r1", {"text": "saved", "usage": {"input_tokens": 1, "output_tokens": 1}})
            with self.assertRaisesRegex(ValueError, "Another process"):
                RequestLog(path, {"temperature": 0.8}, resume=True)
            log.close()
            with self.assertRaisesRegex(ValueError, "use --resume"):
                RequestLog(path, {"temperature": 0.8})
            resumed = RequestLog(path, {"temperature": 0.8}, resume=True)
            self.assertTrue(resumed.cached("r1")["reused_from_checkpoint"])
            resumed.close()
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                RequestLog(path, {"temperature": 0.7}, resume=True)

    def test_context_guard_handles_mapping_outputs_and_never_truncates(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {
            "input_ids": list(range(17)),
            "attention_mask": [1] * 17,
        }
        fake = types.SimpleNamespace(AutoTokenizer=Mock())
        fake.AutoTokenizer.from_pretrained.return_value = tokenizer
        with patch.dict("sys.modules", {"transformers": fake}):
            guard = tokenizer_guard(Path("/cached/tokenizer"), 25)
        payload = {"messages": [], "max_tokens": 8}
        self.assertEqual(guard(payload)["input_tokens"], 17)
        payload["max_tokens"] = 9
        with self.assertRaisesRegex(ValueError, "not truncated"):
            guard(payload)

    def test_32_workers_log_queue_wait_separately(self):
        self.assertEqual(DEFAULT_CONCURRENCY, 64)
        barrier = threading.Barrier(32)

        def task(index):
            if index < 32:
                barrier.wait(timeout=10)
            time.sleep(0.02)
            return {"latency_seconds": 0.02, "usage": {"input_tokens": 1, "output_tokens": 1}}

        rows, stage = _measure_stage("fake", list(range(40)), task, concurrency=32, gpu_index=None)
        self.assertEqual(stage["max_in_flight"], 32)
        self.assertGreater(rows[-1]["execution_timing"]["client_queue_seconds"], 0.02)
        self.assertEqual(rows[-1]["latency_seconds"], 0.02)

    def test_shared_endpoint_limit_covers_parallel_jobs(self):
        endpoint = "http://shared-fake-provider/v1"
        configure_endpoint_limit(endpoint, 2)
        state = {"active": 0, "max": 0}
        lock = threading.Lock()

        def fake(*args, **kwargs):
            with lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.01)
            with lock:
                state["active"] -= 1
            return {"_telemetry": {}}

        with patch("soap_data.telemetry._request_chat_unlimited", side_effect=fake):
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
                list(executor.map(lambda _: request_chat(endpoint + "/chat/completions"), range(6)))
        self.assertEqual(state["max"], 2)


class PreparationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs.jsonl"
        self.metadata = self.root / "metadata.jsonl"
        self.output = self.root / "notes.jsonl"
        write_json(self.root / "configs/cohort_v1.json", {"external_api_allowed": False})
        write_jsonl(
            self.inputs, [{"example_id": "omi_health:1", "conversation": {"raw_text": "Test"}}]
        )
        write_jsonl(
            self.metadata,
            [
                {
                    "example_id": "omi_health:1",
                    "source": {"dataset": "omi_health"},
                    "study": {"partition": "development", "external_api_allowed": False},
                }
            ],
        )

    @staticmethod
    def fake_chat(**kwargs):
        system = kwargs["messages"][0]["content"]
        if system.startswith("Review a draft"):
            text = '{"feedback":[]}'
        elif system.startswith("Select the best draft"):
            text = '{"selected_candidate_id":"candidate-0"}'
        else:
            text = "A synthetic note"
        return {
            "text": text,
            "finish_reason": "stop",
            "latency_seconds": 0.01,
            "seed": kwargs["seed"],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def kwargs(self):
        return {
            "project_root": self.root,
            "input_path": self.inputs,
            "metadata_path": self.metadata,
            "output_path": self.output,
            "model": "Qwen/Qwen3-4B",
            "gpu_index": None,
            "request_log_path": self.root / "requests.jsonl",
        }

    def test_draft_phase_requires_no_auxiliary_and_completion_reuses_all_eight(self):
        with patch("soap_data.rq1._call_chat", side_effect=self.fake_chat) as chat:
            run_rq1(**self.kwargs(), phase="drafts")
            self.assertEqual(chat.call_count, 8)
        artifact = read_jsonl(self.output)[0]
        self.assertEqual(artifact["candidate_count"], 8)
        self.assertNotIn("generated_note", artifact)
        # Eligibility-only changes do not invalidate unchanged generation inputs.
        rows = read_jsonl(self.metadata)
        rows[0]["study"]["external_api_allowed"] = True
        write_jsonl(self.metadata, rows)
        with patch("soap_data.rq1._call_chat", side_effect=self.fake_chat) as chat:
            run_rq1(**self.kwargs(), phase="complete", resume=True)
            self.assertEqual(chat.call_count, 5)  # revision + feedback + three reranks
        rows = read_jsonl(self.output)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(c["reused_from_checkpoint"] for c in rows[-1]["candidate_pool"]))
        self.assertEqual(
            read_json(self.output.with_suffix(".jsonl.manifest.json"))[
                "unique_note_generation_count"
            ],
            9,
        )

    def test_failed_pool_resumes_only_the_missing_request(self):
        state = {"calls": 0}

        def flaky(**kwargs):
            state["calls"] += 1
            if state["calls"] == 3:
                raise RuntimeError("simulated interruption")
            return self.fake_chat(**kwargs)

        with patch("soap_data.rq1._call_chat", side_effect=flaky):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_rq1(**self.kwargs(), phase="drafts")
        # The executor cancels queued tasks after failure; the number still in flight
        # depends on scheduling. Resume must call exactly the uncheckpointed tasks.
        saved = {
            row["operation_id"]
            for row in read_jsonl(self.root / "requests.jsonl")
            if row["event"] == "operation_completed"
        }
        with patch("soap_data.rq1._call_chat", side_effect=self.fake_chat) as chat:
            run_rq1(**self.kwargs(), phase="drafts", resume=True)
            self.assertEqual(chat.call_count, 8 - len(saved))

    def test_full_run_request_counts(self):
        config = read_json(Path(__file__).resolve().parents[1] / "configs/rq1_full_run.json")
        rows = request_counts(config["models"])
        self.assertEqual(sum(r["draft_requests"] for r in rows), 6552)
        self.assertEqual(sum(r["local_requests_total"] for r in rows), 7280)
        self.assertEqual(sum(r["feedback_requests"] + r["reranking_requests"] for r in rows), 2912)
        self.assertEqual(sum(r["final_condition_outputs"] for r in rows), 4368)

    def test_prepare_is_offline_and_records_blockers_before_any_calls(self):
        config = read_json(Path(__file__).resolve().parents[1] / "configs/rq1_full_run.json")
        inputs, metadata = [], []
        for dataset, n in (("aci_bench", 207), ("primock57", 57), ("omi_health", 100)):
            for i in range(n):
                eid = f"{dataset}:{i}"
                inputs.append(
                    {"schema_version": "1", "example_id": eid, "conversation": {"raw_text": "Test"}}
                )
                metadata.append(
                    {
                        "example_id": eid,
                        "source": {"dataset": dataset, "dataset_metadata": {}},
                        "study": {"partition": "evaluation", "external_api_allowed": False},
                    }
                )
        processed = self.root / "data/processed/v1"
        write_jsonl(processed / "evaluation_inputs.jsonl", inputs)
        write_jsonl(processed / "metadata.jsonl", metadata)
        write_json(
            processed / "build_manifest.json",
            {
                "output_sha256": {
                    name: sha256_file(processed / name)
                    for name in ("evaluation_inputs.jsonl", "metadata.jsonl")
                }
            },
        )
        plan_path = self.root / "plan.json"
        write_json(plan_path, config)
        with (
            patch(
                "soap_data.inference_plan.tokenizer_guard",
                return_value=lambda _: {"input_tokens": 10},
            ),
            patch("soap_data.inference_plan.serving_contract", return_value=[{"ready": False}]),
            patch("soap_data.inference_plan.subprocess.run", return_value=Mock(stdout="fake GPU")),
            patch("soap_data.telemetry.request_chat") as chat,
        ):
            result = prepare_inference(
                project_root=self.root, plan_path=plan_path, output_root=self.root / "prepared"
            )
            chat.assert_not_called()
        self.assertEqual(result["inference_requests_made"], 0)
        self.assertTrue(result["draft_phase_blockers"])
        self.assertTrue(result["completion_phase_additional_blockers"])


class CLIPreparationTests(unittest.TestCase):
    def test_cli_routes_64_concurrency_and_resume_flags_to_the_right_commands(self):
        from soap_data.cli import main

        with (
            patch(
                "sys.argv",
                [
                    "soap-data",
                    "rq1-run",
                    "--output",
                    "unused.jsonl",
                    "--phase",
                    "drafts",
                    "--resume",
                ],
            ),
            patch("soap_data.cli.run_rq1", return_value={}) as run,
            redirect_stdout(io.StringIO()),
        ):
            main()
        self.assertEqual(run.call_args.kwargs["concurrency"], 64)
        self.assertEqual(run.call_args.kwargs["temperature"], 0.8)
        self.assertEqual(run.call_args.kwargs["max_tokens"], 4096)
        self.assertEqual(run.call_args.kwargs["max_model_len"], 32768)
        self.assertEqual(run.call_args.kwargs["phase"], "drafts")
        self.assertTrue(run.call_args.kwargs["resume"])
        with (
            patch("sys.argv", ["soap-data", "generate", "--resume"]),
            patch(
                "soap_data.cli.generate", new_callable=AsyncMock, return_value={"errors": 0}
            ) as generate,
            redirect_stdout(io.StringIO()),
        ):
            main()
        self.assertEqual(generate.call_args.kwargs["concurrency"], 64)
        self.assertTrue(generate.call_args.kwargs["resume"])
        with (
            patch("sys.argv", ["soap-data", "judge", "--generated", "unused.jsonl"]),
            patch("soap_data.cli.run_local_judging", return_value={}) as judge,
            redirect_stdout(io.StringIO()),
        ):
            main()
        self.assertNotIn("phase", judge.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
