"""Recovery verifies original measurements and charges failed work to its note."""

import tempfile
import unittest
from pathlib import Path

from soap_data.gpu_recovery import recover_direct_gpu
from soap_data.io import read_jsonl, sha256_file, stable_hash, write_json, write_jsonl


class GpuRecoveryTests(unittest.TestCase):
    def fixture(self, source):
        events, notes = [], []
        for op in ("a", "b"):
            result = {"text": "note " + op, "finish_reason": "stop"}
            events.append(
                {
                    "event": "operation_completed",
                    "operation_id": op,
                    "result": result,
                    "result_sha256": stable_hash(result),
                }
            )
            notes.append(
                {
                    "method": "direct",
                    "status": "success",
                    "generated_note": result["text"],
                    "candidate_pool": [{"execution_timing": {"operation_id": op}}],
                }
            )
        for attempt, op, status in [
            ("1", "a", "success"),
            ("2", "b", "error"),
            ("3", "b", "success"),
        ]:
            events.extend(
                [
                    {
                        "event": "http_attempt_started",
                        "attempt_id": attempt,
                        "operation_id": op,
                        "stage_id": "s",
                        "logged_at_utc": "2026-11-07T03:00:01+00:00",
                    },
                    {
                        "event": "http_attempt_finished",
                        "attempt_id": attempt,
                        "status": status,
                        "usage_raw": {"prompt_tokens": 5, "completion_tokens": 5},
                        "logged_at_utc": "2026-11-07T03:00:09+00:00",
                    },
                ]
            )
        events.extend(
            [
                {
                    "event": "gpu_sample",
                    "stage_id": "s",
                    "gpu_index": 5,
                    "at_utc": "2026-11-07T03:00:00+00:00",
                    "monotonic_seconds": 0,
                    "utilization_percent": 50,
                },
                {
                    "event": "gpu_sample",
                    "stage_id": "s",
                    "gpu_index": 5,
                    "at_utc": "2026-11-07T03:00:10+00:00",
                    "monotonic_seconds": 10,
                    "utilization_percent": 50,
                },
                {
                    "event": "stage_finished",
                    "stage_id": "s",
                    "gpu": {"gpu_active_seconds": 5, "gpu_wall_seconds": 10},
                },
            ]
        )
        write_jsonl(source / "notes.jsonl", notes)
        write_jsonl(source / "requests.jsonl", events)
        self.manifest(source)
        return events

    def manifest(self, source):
        write_json(
            source / "notes.jsonl.manifest.json",
            {
                "output_sha256": sha256_file(source / "notes.jsonl"),
                "request_log_sha256": sha256_file(source / "requests.jsonl"),
                "expected_partition_count": 2,
                "gpu_index": 5,
            },
        )

    def test_failed_attempt_cost_is_included_and_originals_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "original"
            self.fixture(source)
            original = sha256_file(source / "notes.jsonl")
            report = recover_direct_gpu(source=source, output=Path(temp) / "recovered")
            self.assertEqual(report["inference_requests_made"], 0)
            self.assertEqual(report["gpu_wall_seconds"], 10)
            notes = read_jsonl(Path(temp) / "recovered/notes.jsonl")
            self.assertAlmostEqual(notes[0]["gpu_seconds"], 5 / 3)
            self.assertAlmostEqual(notes[1]["gpu_seconds"], 10 / 3)
            self.assertEqual(len(notes[1]["gpu_recovery"]["attempt_ids"]), 2)
            self.assertEqual(sha256_file(source / "notes.jsonl"), original)
            wall = read_jsonl(Path(temp) / "recovered/notes_wall_cost.jsonl")
            self.assertAlmostEqual(sum(r["gpu_seconds"] for r in wall), 10)

    def test_missing_boundary_samples_block_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "original"
            events = self.fixture(source)
            first = next(e for e in events if e["event"] == "gpu_sample")
            first["at_utc"] = "2026-11-07T03:00:02+00:00"
            write_jsonl(source / "requests.jsonl", events)
            self.manifest(source)
            with self.assertRaisesRegex(ValueError, "cover the complete HTTP stage"):
                recover_direct_gpu(source=source, output=Path(temp) / "recovered")

    def test_unknown_failed_attempt_tokens_block_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "original"
            events = self.fixture(source)
            next(e for e in events if e.get("status") == "error")["usage_raw"] = None
            write_jsonl(source / "requests.jsonl", events)
            self.manifest(source)
            with self.assertRaisesRegex(ValueError, "Unknown attempt tokens"):
                recover_direct_gpu(source=source, output=Path(temp) / "recovered")
