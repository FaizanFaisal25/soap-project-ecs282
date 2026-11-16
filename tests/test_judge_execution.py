import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from soap_data.io import read_jsonl, write_json, write_jsonl
from soap_data.judge_progress import remaining_eta
from soap_data.judging import _checkpointed_map, _judge_cost, _validate_labels, run_local_judging


class JudgeExecutionTests(unittest.TestCase):
    def test_actual_provider_cost_is_used_including_zero_cost_cache_hits(self):
        usage = {"input_tokens": 1000, "output_tokens": 2000}
        self.assertEqual(
            _judge_cost(usage, {"usage_raw": {"cost": 0.0123}}, 100, 100),
            (0.0123, "provider_reported"),
        )
        self.assertEqual(
            _judge_cost(usage, {"usage_raw": {"cost": 0}}, 100, 100), (0, "provider_reported")
        )
        with self.assertRaisesRegex(ValueError, "requires reported"):
            _judge_cost(usage, {"request_options": {"provider": {"only": ["a", "b"]}}}, 1, 1)
        with self.assertRaisesRegex(ValueError, "invalid billed"):
            _judge_cost(usage, {"usage_raw": {"cost": float("nan")}}, 1, 1)

    def test_eta_follows_slowest_judge_and_waits_for_its_observations(self):
        fast = {"done": 500, "target": 660, "eta_seconds": 30}
        slow = {"done": 8, "target": 660, "eta_seconds": 7200}
        self.assertEqual(remaining_eta({"fast": fast, "slow": slow}), 7200)
        self.assertIsNone(remaining_eta({"fast": fast, "slow": {**slow, "eta_seconds": None}}))
        self.assertEqual(remaining_eta({"done": {"done": 660, "target": 660, "eta_seconds": 0}}), 0)

    def test_partial_failure_resumes_only_missing_validated_results(self):
        with tempfile.TemporaryDirectory() as temp:
            options = dict(
                stage="judging",
                task_key=lambda x: x,
                configuration={"version": 1},
                checkpoint_dir=Path(temp),
                concurrency=1,
            )
            called = []

            def job(value):
                called.append(value)
                if value == 2:
                    raise ValueError("invalid provider JSON")
                return {"value": value}

            with self.assertRaisesRegex(ValueError, "invalid provider JSON"):
                _checkpointed_map(job, [1, 2], resume=False, **options)
            called.clear()

            def fixed(value):
                called.append(value)
                return {"value": value}

            result = _checkpointed_map(fixed, [1, 2], resume=True, **options)
            self.assertEqual(called, [2])
            self.assertEqual(result, [{"value": 1}, {"value": 2}])
            with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
                _checkpointed_map(
                    fixed, [1, 2], resume=True, **{**options, "configuration": {"version": 2}}
                )

    def test_labels_are_aligned_by_id_without_penalizing_order(self):
        labels = {
            "claim_labels": [
                {"claim_id": "C2", "label": "absent"},
                {"claim_id": "C1", "label": "supported"},
            ],
            "fact_labels": [],
        }
        result = _validate_labels(labels, [], [{"claim_id": "C1"}, {"claim_id": "C2"}])
        self.assertEqual([r["claim_id"] for r in result["claim_labels"]], ["C1", "C2"])
        labels["claim_labels"][1]["claim_id"] = "C1"
        with self.assertRaisesRegex(ValueError, "exactly once"):
            _validate_labels(labels, [], [{"claim_id": "C1"}, {"claim_id": "C2"}])

    def test_repeat_subset_and_full_checkpoint_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_jsonl(
                root / "inputs.jsonl",
                [
                    {"example_id": key, "conversation": {"raw_text": "Take 10 mg."}}
                    for key in ["d:1", "d:2"]
                ],
            )
            write_jsonl(
                root / "metadata.jsonl",
                [
                    {"example_id": key, "source": {"dataset": "d"}, "study": {"judge_subset": True}}
                    for key in ["d:1", "d:2"]
                ],
            )
            write_jsonl(
                root / "notes.jsonl",
                [
                    {
                        "example_id": key,
                        "model": "student",
                        "status": "success",
                        "generated_note": "Take 10 mg.",
                        "condition": "direct",
                    }
                    for key in ["d:1", "d:2"]
                ],
            )
            write_json(root / "subset.json", {"example_ids": ["d:1", "d:2"]})
            write_json(root / "repeat.json", {"example_ids": ["d:1"]})

            def chat(**kwargs):
                if kwargs["system"].startswith("Extract the clinically"):
                    data = {"facts": [{"fact": "Take 10 mg.", "evidence": "Take 10 mg."}]}
                elif kwargs["system"].startswith("Extract atomic"):
                    data = {"claims": [{"claim": "Take 10 mg."}]}
                else:
                    data = {
                        "claim_labels": [{"claim_id": "C1", "label": "supported"}],
                        "fact_labels": [{"fact_id": "F1", "label": "fully_included"}],
                    }
                return json.dumps(data), {"input_tokens": 10, "output_tokens": 10}

            options = dict(
                inputs_path=root / "inputs.jsonl",
                metadata_path=root / "metadata.jsonl",
                generated_paths=[root / "notes.jsonl"],
                judge_subset_path=root / "subset.json",
                repeat_subset_path=root / "repeat.json",
                repeats=2,
                evidence_path=root / "evidence.json",
                output_path=root / "labels.jsonl",
                checkpoint_dir=root / "checkpoints",
                model="local-judge",
            )
            with patch("soap_data.judging._chat", side_effect=chat) as calls:
                result = run_local_judging(**options)
                self.assertEqual(result["judge_result_count"], 3)
                self.assertEqual(calls.call_count, 7)
                calls.reset_mock()
                run_local_judging(**options, resume=True)
                calls.assert_not_called()
            rows = read_jsonl(root / "labels.jsonl")
            self.assertEqual(
                [(r["example_id"], r["repeat"]) for r in rows], [("d:1", 1), ("d:1", 2), ("d:2", 1)]
            )
            imported = root / "import.jsonl"
            write_jsonl(imported, rows[:1])
            with patch("soap_data.judging._chat", side_effect=chat) as calls:
                run_local_judging(
                    **{**options, "checkpoint_dir": root / "new_route"},
                    import_judgments_path=imported,
                )
                self.assertEqual(calls.call_count, 2)
            imported_rows = read_jsonl(root / "labels.jsonl")
            self.assertEqual(imported_rows[0]["claim_labels"], rows[0]["claim_labels"])
            self.assertIn("checkpoint_origin", imported_rows[0])
            write_jsonl(imported, [{**rows[0], "candidate_note_sha256": "0" * 64}])
            with patch("soap_data.judging._chat") as calls:
                with self.assertRaisesRegex(ValueError, "differs from the frozen"):
                    run_local_judging(
                        **{**options, "checkpoint_dir": root / "invalid_import"},
                        import_judgments_path=imported,
                    )
                calls.assert_not_called()
