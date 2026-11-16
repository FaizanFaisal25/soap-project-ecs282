from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from soap_data.acquire import _safe_extract
from soap_data.adapters.aci_bench import _guess_split
from soap_data.cohort import apply_cohort_metadata
from soap_data.evaluation import (
    DOSE_RE,
    NEGATION_RE,
    _aggregate_rows,
    _bootstrap_macro_difference,
    _judge_coverage,
    _lexical_overlap,
    _plateau_signals,
    _spearman,
    evaluate_references,
    score_judgments,
)
from soap_data.generation import _message_text, generate
from soap_data.io import read_json, read_jsonl, stable_hash, write_json, write_jsonl
from soap_data.judging import run_local_judging
from soap_data.normalize import role
from soap_data.rq1 import _measure_stage, _proposal_model_role, run_rq1
from soap_data.runtime import token_usage, validate_number


class AuditFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "inputs.jsonl"
        self.targets = self.root / "targets.jsonl"
        self.metadata = self.root / "metadata.jsonl"
        self.generated = self.root / "generated.jsonl"
        self.scores = self.root / "scores.jsonl"
        self.output = self.root / "report.json"
        self.conversation = "Doctor: Take 10 mg. Patient: No fever."
        self.note = "S: No fever. P: Take 10 mg."
        write_jsonl(
            self.inputs,
            [{"example_id": "omi_health:1", "conversation": {"raw_text": self.conversation}}],
        )
        write_jsonl(
            self.targets,
            [{"example_id": "omi_health:1", "reference_note": {"raw_text": self.note}}],
        )
        self.meta = {
            "example_id": "omi_health:1",
            "source": {"dataset": "omi_health"},
            "study": {
                "reporting_groups": ["omi_health"],
                "judge_subset": True,
                "partition": "development",
                "external_api_allowed": False,
            },
        }
        write_jsonl(self.metadata, [self.meta])
        self.candidate = {
            "example_id": "omi_health:1",
            "model": "m",
            "method": "direct",
            "condition": "direct",
            "candidate_id": "m::direct",
            "generated_note": self.note,
            "input_sha256": stable_hash(self.conversation),
            "status": "success",
            "gpu_seconds": 1.0,
            "latency_seconds": 1.0,
        }
        write_jsonl(self.generated, [self.candidate])
        self.score = {
            "example_id": "omi_health:1",
            "candidate_id": "m::direct",
            "judge_model": "judge",
            "model_under_test": "m",
            "method": "direct",
            "condition": "direct",
            "unsupported_claim_rate": 0.0,
            "completeness": 1.0,
            "candidate_note_sha256": stable_hash(self.note),
            "input_sha256": stable_hash(self.conversation),
            "evidence_sha256": "a" * 64,
        }

    def evaluate(self):
        return evaluate_references(
            inputs_path=self.inputs,
            targets_path=self.targets,
            metadata_path=self.metadata,
            generated_paths=[self.generated],
            output_path=self.output,
            judgment_scores_path=self.scores,
            bootstrap_resamples=100,
        )


class EvaluationAuditTests(AuditFixture):
    def test_note_formatting_variants_are_scored_without_section_parsing(self):
        variants = [
            "S: No fever. P: Take 10 mg.",
            "S: No fever.\n\nP: Take 10 mg.",
            "Subjective: No fever.\nPlan: Take 10 mg.",
            "History: No fever.\nPlan: Take 10 mg.",
            "No fever. Take 10 mg.",
        ]
        write_jsonl(
            self.generated,
            [
                {
                    **self.candidate,
                    "condition": str(i),
                    "candidate_id": f"m::{i}",
                    "generated_note": text,
                }
                for i, text in enumerate(variants)
            ],
        )
        evaluate_references(
            inputs_path=self.inputs,
            targets_path=self.targets,
            metadata_path=self.metadata,
            generated_paths=[self.generated],
            output_path=self.output,
            bootstrap_resamples=100,
        )
        rows = read_jsonl(self.output.with_suffix(".json.examples.jsonl"))
        self.assertEqual([r["generated_note"] for r in rows], variants)
        self.assertTrue(all(r["rougeL"] > 0 for r in rows))
        self.assertEqual(rows[0]["rougeL"], rows[1]["rougeL"])

    def test_local_auxiliary_tokens_are_not_billed_as_hosted_usage(self):
        write_jsonl(
            self.generated,
            [
                {
                    **self.candidate,
                    "auxiliary_token_usage": {"input_tokens": 1000, "output_tokens": 1000},
                }
            ],
        )
        evaluate_references(
            inputs_path=self.inputs,
            targets_path=self.targets,
            metadata_path=self.metadata,
            generated_paths=[self.generated],
            output_path=self.output,
            api_input_usd_per_million=1000000,
            api_output_usd_per_million=1000000,
            bootstrap_resamples=100,
        )
        result = read_jsonl(self.output.with_suffix(".json.examples.jsonl"))[0]
        self.assertEqual(result["api_cost_usd"], 0)

    def test_cost_axis_uses_all_generated_notes_not_only_judged_notes(self):
        second_input = {"example_id": "omi_health:2", "conversation": {"raw_text": "Another visit"}}
        write_jsonl(self.inputs, [read_jsonl(self.inputs)[0], second_input])
        write_jsonl(
            self.targets,
            [
                read_jsonl(self.targets)[0],
                {"example_id": "omi_health:2", "reference_note": {"raw_text": self.note}},
            ],
        )
        write_jsonl(
            self.metadata,
            [
                self.meta,
                {
                    **self.meta,
                    "example_id": "omi_health:2",
                    "study": {"reporting_groups": ["omi_health"]},
                },
            ],
        )
        write_jsonl(
            self.generated,
            [
                self.candidate,
                {
                    **self.candidate,
                    "example_id": "omi_health:2",
                    "input_sha256": stable_hash("Another visit"),
                    "gpu_seconds": 9.0,
                },
            ],
        )
        write_jsonl(self.scores, [self.score])
        self.evaluate()
        point = read_json(self.output)["cost_quality_points_by_judge"][0]
        self.assertEqual(point["n"], 1)
        self.assertEqual(point["cost_cohort_n"], 2)
        self.assertAlmostEqual(point["mean_cost_usd"], 5 / 3600)

    def test_union_of_partial_conditions_is_not_full_cohort_coverage(self):
        write_jsonl(
            self.inputs,
            [
                read_jsonl(self.inputs)[0],
                {"example_id": "omi_health:2", "conversation": {"raw_text": "Another visit"}},
            ],
        )
        write_jsonl(
            self.targets,
            [
                read_jsonl(self.targets)[0],
                {"example_id": "omi_health:2", "reference_note": {"raw_text": self.note}},
            ],
        )
        write_jsonl(
            self.metadata,
            [
                self.meta,
                {
                    **self.meta,
                    "example_id": "omi_health:2",
                    "study": {"reporting_groups": ["omi_health"]},
                },
            ],
        )
        write_jsonl(
            self.generated,
            [
                self.candidate,
                {
                    **self.candidate,
                    "example_id": "omi_health:2",
                    "input_sha256": stable_hash("Another visit"),
                    "method": "refinement",
                    "condition": "refinement",
                    "candidate_id": "m::refinement",
                },
            ],
        )
        write_jsonl(self.scores, [self.score])
        self.evaluate()
        self.assertFalse(read_json(self.output)["selection"]["is_full_cohort"])

    def test_full_judge_coverage_requires_assessable_scores_and_verified_content(self):
        rows = [
            {
                "judge_model": "j",
                "model_under_test": "m",
                "condition": "direct",
                "example_id": str(i),
                "content_verified": True,
                "unsupported_claim_rate": 0.1,
                "completeness": 0.9,
            }
            for i in range(50)
        ]
        expected = {str(i) for i in range(50)}
        self.assertTrue(_judge_coverage(rows, expected)[0]["complete"])
        rows[0]["unsupported_claim_rate"] = None
        self.assertFalse(_judge_coverage(rows, expected)[0]["complete"])
        rows[0]["unsupported_claim_rate"] = 0.1
        rows[0]["content_verified"] = False
        self.assertFalse(_judge_coverage(rows, expected)[0]["complete"])

    def test_note_count_scaling_ignores_usd_order_and_needs_no_gpu_measurement(self):
        points = [
            {
                "judge_model": "j",
                "model": "m",
                "method": method,
                "condition": condition,
                "generation_note_count": count,
                "mean_cost_usd": None,
                "cost_measurement_complete": False,
            }
            for method, condition, count in (
                ("best_of_n", "best_of_n_n8", 8),
                ("refinement", "refinement", 2),
                ("best_of_n", "best_of_n_n4", 4),
                ("direct", "direct", 1),
                ("best_of_n", "best_of_n_n2", 2),
            )
        ]
        signals = _plateau_signals(points, [], [], axis="generation_note_count")
        self.assertEqual(
            [(row["previous_budget"], row["current_budget"]) for row in signals],
            [(1, 2), (2, 4), (4, 8)],
        )
        self.assertEqual(_plateau_signals(points, [], []), [])
        for point in points:
            point["mean_cost_usd"] = 100 / point["generation_note_count"]
            point["cost_measurement_complete"] = True
        self.assertEqual(
            signals,
            [
                {**row, "previous_mean_cost_usd": None, "current_mean_cost_usd": None}
                for row in _plateau_signals(points, [], [], axis="generation_note_count")
            ],
        )

    def test_stale_note_judgment_is_rejected(self):
        self.score["candidate_note_sha256"] = stable_hash("another note")
        write_jsonl(self.scores, [self.score])
        with self.assertRaisesRegex(ValueError, "Stale judge score"):
            self.evaluate()
        self.assertFalse(self.output.exists())

    def test_spoofed_condition_and_duplicate_repeat_are_rejected(self):
        self.score["condition"] = "refinement"
        write_jsonl(self.scores, [self.score])
        with self.assertRaisesRegex(ValueError, "condition does not match"):
            self.evaluate()
        self.score["condition"] = "direct"
        write_jsonl(self.scores, [self.score, self.score])
        with self.assertRaisesRegex(ValueError, "Duplicate scored judgment"):
            self.evaluate()

    def test_nonfinite_cost_and_truncated_notes_are_rejected(self):
        for update in (
            {"gpu_seconds": float("nan")},
            {"auxiliary_api_cost_usd": -1},
            {"finish_reason": "length"},
        ):
            candidate = {**self.candidate, **update}
            if "gpu_seconds" in update:
                # Provider/import JSON may contain JavaScript's nonstandard NaN constant.
                self.generated.write_text(json.dumps(candidate) + "\n")
            else:
                write_jsonl(self.generated, [candidate])
            write_jsonl(self.scores, [self.score])
            with self.assertRaises(ValueError):
                self.evaluate()

    def test_plateau_improvement_has_correct_direction_for_both_pair_orders(self):
        points = [
            {
                "judge_model": "j",
                "model": "m",
                "condition": condition,
                "mean_cost_usd": cost,
                "cost_measurement_complete": True,
            }
            for condition, cost in [("direct", 1), ("refinement", 2)]
        ]
        coverage = [
            {"judge_model": "j", "model": "m", "condition": condition, "complete": True}
            for condition in ("direct", "refinement")
        ]
        for reverse in (False, True):
            comparisons = []
            for metric, delta in [("unsupported_claim_rate", 0.2), ("completeness", -0.3)]:
                sign = -1 if reverse else 1
                value = delta * sign
                comparisons.append(
                    {
                        "judge_model": "j",
                        "model": "m",
                        "first_condition": "refinement" if reverse else "direct",
                        "second_condition": "direct" if reverse else "refinement",
                        "metric": metric,
                        "macro_datasets_equal_weight": {
                            "n": 50,
                            "mean_difference": value,
                            "ci95": [value - 0.01, value + 0.01],
                        },
                    }
                )
            signal = _plateau_signals(points, comparisons, coverage)[0]
            self.assertEqual(signal["signal"], "both_primary_judge_metrics_improve")
            self.assertAlmostEqual(
                signal["unsupported_claim_rate_delta_current_minus_previous"]["mean_difference"],
                -0.2,
            )
            self.assertAlmostEqual(
                signal["completeness_delta_current_minus_previous"]["mean_difference"], 0.3
            )

    def test_bootstrap_is_invariant_to_input_order(self):
        left = [
            {"example_id": f"d:{i}", "dataset": "a" if i % 2 else "b", "rougeL": i / 10}
            for i in range(8)
        ]
        right = [{**row, "rougeL": 0} for row in left]
        args = {"resamples": 100, "seed": 282}
        self.assertEqual(
            _bootstrap_macro_difference(left, right, **args),
            _bootstrap_macro_difference(left[::-1], right[::-1], **args),
        )

    def test_partial_resource_measurement_is_not_a_total_cost(self):
        rows = [
            {"model": "m", "gpu_seconds": value, "api_cost_usd": 0.1, "latency_seconds": 1}
            for value in (3.0, None)
        ]
        result = _aggregate_rows(rows, group_keys=("model",), gpu_hour_usd=1)[0]
        self.assertIsNone(result["total_cost_usd"])
        self.assertIsNone(result["gpu_seconds_total"])
        self.assertEqual(result["measured_gpu_seconds_subtotal"], 3)
        self.assertFalse(result["gpu_measurement_complete"])

    def test_decimal_dose_and_negation_diagnostics(self):
        self.assertEqual(_lexical_overlap(".5\nmg", ".5 mg", DOSE_RE)["f1"], 1)
        self.assertEqual(_lexical_overlap(".5 mg", "5 mg", DOSE_RE)["f1"], 0)
        self.assertEqual(_lexical_overlap("I deny fever", "I deny fever", NEGATION_RE)["f1"], 1)
        self.assertIsNone(_spearman([1, 1], [2, 2]))


class JudgeAuditTests(AuditFixture):
    def rows(self):
        rows = []
        for judge in ("a", "b"):
            for example in ("d:1", "d:2"):
                for index, condition in enumerate(("direct", "refinement", "best_of_n_n2")):
                    n = index if judge == "a" else 2 - index
                    for repeat in (1, 2, 3):
                        claims = [
                            {"claim_id": f"C{i + 1}", "label": "supported" if i < n else "absent"}
                            for i in range(2)
                        ]
                        facts = [
                            {
                                "fact_id": f"F{i + 1}",
                                "label": "fully_included" if i < n else "missing",
                            }
                            for i in range(2)
                        ]
                        rows.append(
                            {
                                "example_id": example,
                                "dataset": "d",
                                "candidate_id": f"m::{condition}",
                                "model_under_test": "m",
                                "method": condition if condition != "best_of_n_n2" else "best_of_n",
                                "condition": condition,
                                "judge_model": judge,
                                "repeat": repeat,
                                "evidence_sha256": "a" * 64,
                                "claim_labels": claims[::-1] if repeat == 2 else claims,
                                "fact_labels": facts[::-1] if repeat == 2 else facts,
                            }
                        )
        return rows

    def test_rankings_compare_conditions_and_repeats_align_ids(self):
        path = self.root / "judgments.jsonl"
        write_jsonl(path, self.rows())
        score_judgments([path], self.output)
        report = read_json(self.output)
        rankings = report["agreement"]["method_rankings"]
        self.assertEqual(len(rankings), 2)
        for ranking in rankings:
            self.assertEqual(len(ranking["conditions"]), 3)
            self.assertAlmostEqual(ranking["spearman_rank_correlation"], -1)
        consistency = report["agreement"]["repeat_consistency"]
        self.assertEqual(consistency["paired_repeat_label_agreement"], 1)
        self.assertEqual(len(consistency["score_correlations_by_judge_and_metric"]), 4)
        self.assertTrue(
            all(
                row["paired_rating_count"] == 18
                for row in consistency["score_correlations_by_judge_and_metric"]
            )
        )

    def test_different_evidence_is_rejected_without_output_artifacts(self):
        rows = self.rows()
        rows[-1]["evidence_sha256"] = "b" * 64
        path = self.root / "judgments.jsonl"
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "identical shared evidence"):
            score_judgments([path], self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_suffix(".json.examples.jsonl").exists())

    def test_full_subset_failure_does_not_leave_scored_sidecar(self):
        path = self.root / "judgments.jsonl"
        write_jsonl(path, self.rows()[:1])
        subset = self.root / "subset.json"
        write_json(subset, {"example_ids": [f"d:{i}" for i in range(50)]})
        with self.assertRaisesRegex(ValueError, "full 50-conversation"):
            score_judgments([path], self.output, require_full_subset=True, judge_subset_path=subset)
        self.assertFalse(self.output.with_suffix(".json.examples.jsonl").exists())

    def test_judge_evidence_reuse_proofs_and_blinding(self):
        subset = self.root / "subset.json"
        write_json(subset, {"example_ids": ["omi_health:1"]})
        evidence = self.root / "evidence.json"
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            if kwargs["system"].startswith("Extract the clinically"):
                data = {"facts": [{"fact": "Dose is 10 mg", "evidence": "Take 10 mg."}]}
            elif kwargs["system"].startswith("Extract atomic"):
                data = {"claims": [{"claim": "Dose is 10 mg"}]}
            else:
                data = {
                    "claim_labels": [{"claim_id": "C1", "label": "supported"}],
                    "fact_labels": [{"fact_id": "F1", "label": "fully_included"}],
                }
            return json.dumps(data), {"input_tokens": 10, "output_tokens": 10}

        kwargs = {
            "inputs_path": self.inputs,
            "metadata_path": self.metadata,
            "generated_paths": [self.generated],
            "judge_subset_path": subset,
            "output_path": self.root / "labels.jsonl",
            "evidence_path": evidence,
            "model": "local-judge",
        }
        with patch("soap_data.judging._chat", side_effect=chat):
            run_local_judging(**kwargs)
            self.assertEqual(len(calls), 3)
            run_local_judging(**kwargs)
            self.assertEqual(len(calls), 4)
        label = read_jsonl(kwargs["output_path"])[0]
        self.assertEqual(label["candidate_note_sha256"], stable_hash(self.note))
        self.assertNotIn("m::direct", calls[-1]["user"])
        self.assertNotIn("local-judge", calls[-1]["user"])
        score_judgments([kwargs["output_path"]], self.output)
        scored = read_jsonl(self.output.with_suffix(".json.examples.jsonl"))[0]
        self.assertEqual(scored["candidate_note_sha256"], stable_hash(self.note))

    def test_hosted_calls_remain_blocked_before_network(self):
        subset = self.root / "subset.json"
        write_json(subset, {"example_ids": ["omi_health:1"]})
        with patch("soap_data.judging._request_json") as request:
            with self.assertRaisesRegex(ValueError, "explicit --allow-external"):
                run_local_judging(
                    inputs_path=self.inputs,
                    metadata_path=self.metadata,
                    generated_paths=[self.generated],
                    judge_subset_path=subset,
                    output_path=self.output,
                    model="hosted",
                    base_url="https://example.invalid/v1",
                )
            request.assert_not_called()


class RuntimeAuditTests(AuditFixture):
    def test_failed_jsonl_write_keeps_previous_valid_artifact(self):
        write_jsonl(self.output, [{"old": True}])
        previous = self.output.read_bytes()
        with self.assertRaises(ValueError):
            write_jsonl(self.output, [{"new": True}, {"bad": float("nan")}])
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_truncated_completion_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete completion"):
            _message_text(
                {"choices": [{"message": {"content": "partial note"}, "finish_reason": "length"}]}
            )

    def test_bad_measurements_usage_and_jsonl_are_rejected(self):
        for value in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                validate_number(value, "cost")
        for value in ({"input_tokens": -1}, {"input_tokens": 1.5}, {"input_tokens": True}):
            with self.assertRaises(ValueError):
                token_usage(value)
        path = self.root / "bad.jsonl"
        for contents in ("[1,2]\n", '{"cost":NaN}\n'):
            path.write_text(contents)
            with self.assertRaises(ValueError):
                read_jsonl(path)

    def test_sampler_stops_when_request_fails(self):
        with patch("soap_data.rq1._GpuSampler") as sampler:
            with self.assertRaisesRegex(RuntimeError, "request failed"):
                _measure_stage(
                    "failed",
                    [1],
                    lambda _: (_ for _ in ()).throw(RuntimeError("request failed")),
                    concurrency=1,
                    gpu_index=5,
                )
            sampler.return_value.stop.assert_called_once()

    def test_metadata_duplicates_rejected_before_discovery(self):
        write_jsonl(self.metadata, [self.meta, self.meta])
        with patch("soap_data.generation._discover_model") as discover:
            with self.assertRaisesRegex(ValueError, "unique non-empty"):
                asyncio.run(
                    generate(
                        input_path=self.inputs, metadata_path=self.metadata, output_path=self.output
                    )
                )
            discover.assert_not_called()

    def test_original_split_and_external_permission_types(self):
        self.assertEqual(_guess_split(Path("/tmp/train/aci/test1.parquet")), "test1")
        self.assertEqual(role("Speaker 0"), "unknown")
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            apply_cohort_metadata([], external_api_allowed="false", judge_ids=set())
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("../escaped.txt", "bad")
        with self.assertRaisesRegex(ValueError, "Unsafe path"):
            _safe_extract(archive, self.root / "extracted")
        self.assertFalse((self.root / "escaped.txt").exists())

    def test_both_model_families_have_correct_proposal_roles(self):
        for model in ("google/gemma-4-E4B-it", "Qwen/Qwen3-4B"):
            self.assertEqual(_proposal_model_role(model), "proposal_full_method_model")
        for model in ("google/gemma-4-E2B-it", "Qwen/Qwen3-8B"):
            self.assertTrue(_proposal_model_role(model).startswith("proposal_direct_only_model"))

    def test_rq1_methods_share_prefix_and_count_all_tokens(self):
        write_json(self.root / "configs/cohort_v1.json", {"external_api_allowed": False})

        def chat(**kwargs):
            system = kwargs["messages"][0]["content"]
            if system.startswith("Review a draft"):
                text = '{"feedback":[]}'
            elif system.startswith("Select the best draft"):
                text = '{"selected_candidate_id":"candidate-1"}'
            elif "Revise the supplied draft" in system:
                text = "Revised note"
            else:
                text = f"Draft seed {kwargs['seed']}"
            return {
                "text": text,
                "finish_reason": "stop",
                "usage": {"input_tokens": 10, "output_tokens": 5},
                "latency_seconds": 0.01,
            }

        with patch("soap_data.rq1._call_chat", side_effect=chat) as calls:
            run_rq1(
                project_root=self.root,
                input_path=self.inputs,
                metadata_path=self.metadata,
                output_path=self.output,
                model="Qwen/Qwen3-4B",
                methods=["direct", "refinement", "best_of_n"],
                n_values=[2, 4, 8],
                gpu_index=None,
            )
        rows = {row["condition"]: row for row in read_jsonl(self.output)}
        self.assertEqual(len(rows), 5)
        for n in (2, 4, 8):
            self.assertEqual(
                rows[f"best_of_n_n{n}"]["candidate_pool"],
                rows["best_of_n_n8"]["candidate_pool"][:n],
            )
            self.assertEqual(rows[f"best_of_n_n{n}"]["generation_note_count"], n)
            self.assertEqual(rows[f"best_of_n_n{n}"]["target_budget_multiple"], n)
        generator_calls = [c for c in calls.call_args_list if not c.kwargs.get("json_mode")]
        self.assertEqual(len(generator_calls), 9)
        self.assertTrue(all(c.kwargs["temperature"] == 0.8 for c in generator_calls))
        self.assertEqual(len(calls.call_args_list) - len(generator_calls), 4)
        self.assertEqual(rows["refinement"]["generation_note_count"], 2)
        self.assertEqual(rows["direct"]["generation_note_count"], 1)
        self.assertEqual(
            rows["direct"]["generated_note"], rows["refinement"]["candidate_pool"][0]["note"]
        )
        self.assertEqual(rows["refinement"]["usage"]["output_tokens"], 10)
        self.assertEqual(rows["best_of_n_n8"]["usage"]["output_tokens"], 40)
        self.assertEqual(rows["best_of_n_n8"]["auxiliary_token_usage"]["output_tokens"], 5)

    def test_fixed_evaluation_budgets_require_no_pilot_file(self):
        write_json(self.root / "configs/cohort_v1.json", {"external_api_allowed": False})
        inputs = [
            {"example_id": f"omi_health:{i}", "conversation": {"raw_text": "Visit"}}
            for i in range(364)
        ]
        write_jsonl(self.inputs, inputs)
        write_jsonl(
            self.metadata,
            [
                {**self.meta, "example_id": row["example_id"], "study": {"partition": "evaluation"}}
                for row in inputs
            ],
        )
        kwargs = {
            "project_root": self.root,
            "input_path": self.inputs,
            "metadata_path": self.metadata,
            "output_path": self.output,
            "partition": "evaluation",
            "model": "Qwen/Qwen3-4B",
            "auxiliary_base_url": "https://api.example.test/v1",
            "auxiliary_model": "gpt-6-luna",
            "auxiliary_input_usd_per_million": 1,
        }
        with (
            patch(
                "soap_data.rq1._validate_aux_endpoint",
                return_value=("https://api.example.test/v1", False),
            ),
            patch(
                "soap_data.rq1._measure_stage", side_effect=RuntimeError("generation starts")
            ) as stage,
        ):
            with self.assertRaisesRegex(RuntimeError, "generation starts"):
                run_rq1(**kwargs)
            stage.assert_called_once()
            for invalid in ([2, 3, 8], [2, 4], [2.0, 4, 8]):
                with self.assertRaisesRegex(ValueError, "note-count budgets|all fixed N"):
                    run_rq1(**kwargs, n_values=invalid)
            with self.assertRaisesRegex(ValueError, "temperature 0.8"):
                run_rq1(**kwargs, temperature=0.7)


class ConcurrentHTTPTests(AuditFixture):
    def test_generation_sends_64_requests_with_matching_qwen_contract(self):
        state = {"active": 0, "maximum": 0, "payloads": []}
        lock = threading.Lock()
        barrier = threading.Barrier(64)

        class Server(ThreadingHTTPServer):
            request_queue_size = 128
            daemon_threads = True

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = {"data": [{"id": "Qwen/Qwen3-4B"}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    state["active"] += 1
                    state["maximum"] = max(state["maximum"], state["active"])
                    state["payloads"].append(payload)
                try:
                    barrier.wait(timeout=20)
                    body = {
                        "choices": [
                            {
                                "message": {
                                    "content": "S: No fever.\nO: Not documented\n"
                                    "A: Not documented\nP: Take 10 mg."
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    }
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(body).encode())
                finally:
                    with lock:
                        state["active"] -= 1

        server = Server(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            write_jsonl(
                self.inputs,
                [
                    {
                        "example_id": f"omi_health:{i}",
                        "conversation": {"raw_text": self.conversation},
                    }
                    for i in range(64)
                ],
            )
            result = asyncio.run(
                generate(
                    input_path=self.inputs,
                    output_path=self.output,
                    base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    concurrency=64,
                    retries=0,
                    timeout=30,
                )
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertEqual(result["successes"], 64)
        self.assertEqual(state["maximum"], 64)
        self.assertTrue(
            all(
                p["model"] == "Qwen/Qwen3-4B"
                and p["chat_template_kwargs"]["enable_thinking"] is False
                and p["temperature"] == 0.8
                for p in state["payloads"]
            )
        )
