from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from soap_data.adapters.aci_bench import _conversation_and_turns
from soap_data.adapters.aci_bench import load as load_aci
from soap_data.adapters.omi_health import load as load_omi
from soap_data.adapters.primock57 import parse_textgrid
from soap_data.evaluation import evaluate_references, rouge_scores, score_judgments
from soap_data.generation import _message_text, _select_prompt, _validate_local_url, generate
from soap_data.io import sha256_file, stable_hash, write_json, write_jsonl
from soap_data.judging import _validate_labels
from soap_data.normalize import parse_soap_sections, text
from soap_data.rq1 import (
    RQ1_RUNNER_VERSION,
    _feedback_items,
    _select_candidate,
    _validate_aux_endpoint,
    freeze_rq1_budgets,
)


class NormalizationTests(unittest.TestCase):
    def test_text_preserves_words_and_normalizes_line_endings(self) -> None:
        self.assertEqual(text("  10 mg\r\nnot taking  "), "10 mg\nnot taking")

    def test_soap_parser_is_best_effort(self) -> None:
        parsed, status = parse_soap_sections(
            "S: symptoms\nO: vitals\nA: likely viral\nP: follow up"
        )
        self.assertEqual(status, "parsed")
        self.assertEqual(parsed["subjective"], "symptoms")
        self.assertEqual(parsed["plan"], "follow up")
        self.assertEqual(parse_soap_sections("free text"), (None, "unparsed"))


class GenerationTests(unittest.TestCase):
    def test_dataset_specific_prompt_selection(self) -> None:
        omi_prompt_id, omi_prompt = _select_prompt("omi_health")
        primock_prompt_id, primock_prompt = _select_prompt("primock57")
        aci_prompt_id, aci_prompt = _select_prompt("aci_bench", "virtassist")
        self.assertEqual(omi_prompt_id, "omi_health")
        self.assertIn("S:", omi_prompt)
        self.assertEqual(primock_prompt_id, "primock57")
        self.assertIn("PMH:", primock_prompt)
        self.assertEqual(aci_prompt_id, "aci_bench_virtassist")
        self.assertIn("Medical Reasoning:", aci_prompt)
        with self.assertRaises(ValueError):
            _select_prompt("unknown_dataset")

    def test_generation_endpoint_must_be_local(self) -> None:
        self.assertEqual(
            _validate_local_url("http://127.0.0.1:8005/v1/"),
            "http://127.0.0.1:8005/v1",
        )
        with self.assertRaises(ValueError):
            _validate_local_url("https://api.example.com/v1")

    def test_generation_concurrency_is_capped_at_vllm_capacity(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 64"):
            asyncio.run(generate(input_path=Path("unused.jsonl"), concurrency=65))

    def test_completion_content_is_extracted(self) -> None:
        text, finish_reason, usage = _message_text(
            {
                "choices": [
                    {
                        "message": {"content": "Subjective: no symptoms reported"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 5},
            }
        )
        self.assertEqual(text, "Subjective: no symptoms reported")
        self.assertEqual(finish_reason, "stop")
        self.assertEqual(usage, {"completion_tokens": 5})


class EvaluationTests(unittest.TestCase):
    def test_rouge_metrics_perfect_and_empty(self) -> None:
        exact = rouge_scores("S: fever", "S: fever")
        self.assertEqual(exact["rouge1"]["f1"], 1.0)
        self.assertEqual(exact["rouge2"]["f1"], 1.0)
        self.assertEqual(exact["rougeL"]["recall"], 1.0)
        empty = rouge_scores("", "fever")
        self.assertEqual(empty["rouge1"]["f1"], 0.0)

    def test_reference_evaluation_joins_ids_and_reports_cost_as_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs.jsonl"
            targets = root / "targets.jsonl"
            metadata = root / "metadata.jsonl"
            generated = root / "generated.jsonl"
            judgment_scores = root / "judgment_scores.jsonl"
            output = root / "evaluation.json"
            (inputs).write_text(
                json.dumps({"example_id": "d:x", "conversation": {"raw_text": "[doctor] Fever."}})
                + "\n",
                encoding="utf-8",
            )
            (targets).write_text(
                json.dumps({"example_id": "d:x", "reference_note": {"raw_text": "S: fever"}})
                + "\n",
                encoding="utf-8",
            )
            (metadata).write_text(
                json.dumps(
                    {
                        "example_id": "d:x",
                        "source": {"dataset": "d", "source_split": "test"},
                        "study": {"reporting_groups": ["d"]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (generated).write_text(
                json.dumps(
                    {
                        "example_id": "d:x",
                        "model": "small-local",
                        "status": "success",
                        "input_sha256": stable_hash("[doctor] Fever."),
                        "generated_note": "S: fever",
                        "latency_seconds": 1.2,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            judgment_scores.write_text(
                json.dumps(
                    {
                        "example_id": "d:x",
                        "candidate_id": "small-local::direct",
                        "judge_model": "local-judge",
                        "model_under_test": "small-local",
                        "method": "direct",
                        "condition": "direct",
                        "unsupported_claim_rate": 0.25,
                        "completeness": 0.75,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            result = evaluate_references(
                inputs_path=inputs,
                targets_path=targets,
                metadata_path=metadata,
                generated_paths=[generated],
                output_path=output,
                judgment_scores_path=judgment_scores,
                bootstrap_resamples=100,
            )
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["evaluated_notes"], 1)
            self.assertEqual(report["aggregates_overall"][0]["rougeL"], 1.0)
            self.assertIsNone(report["aggregates_overall"][0]["total_cost_usd"])
            self.assertEqual(
                report["cost_quality_points_by_judge"][0]["unsupported_claim_rate"], 0.25
            )
            self.assertIsNone(report["cost_quality_points_by_judge"][0]["mean_cost_usd"])

    def test_judge_score_and_inter_judge_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            judgment = root / "judgments.jsonl"
            rows = []
            for model, claim_label in (("judge-a", "supported"), ("judge-b", "absent")):
                rows.append(
                    {
                        "example_id": "d:x",
                        "candidate_id": "candidate-1",
                        "judge_model": model,
                        "model_under_test": "small",
                        "method": "direct",
                        "condition": "direct",
                        "claim_labels": [{"claim_id": "C1", "label": claim_label}],
                        "fact_labels": [{"fact_id": "F1", "label": "fully_included"}],
                    }
                )
            judgment.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "score.json"
            score_judgments([judgment], output)
            report = json.loads(output.read_text(encoding="utf-8"))
            pair = report["agreement"]["pairwise"][0]
            self.assertEqual(pair["claim_label_agreement"], 0.0)
            self.assertEqual(pair["fact_label_agreement"], 1.0)
            self.assertEqual(report["aggregates"][0]["completeness"], 1.0)
            self.assertFalse(report["full_frozen_subset_coverage"])

    def test_evaluation_reports_cost_matched_method_and_paired_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ids = ["d:1", "d:2"]
            inputs = root / "inputs.jsonl"
            targets = root / "targets.jsonl"
            metadata = root / "metadata.jsonl"
            generated = root / "generated.jsonl"
            scores = root / "scores.jsonl"
            output = root / "evaluation.json"
            write_jsonl(
                inputs,
                [
                    {"example_id": example_id, "conversation": {"raw_text": "Visit."}}
                    for example_id in ids
                ],
            )
            write_jsonl(
                targets,
                [
                    {
                        "example_id": example_id,
                        "reference_note": {"raw_text": "S: Fever 10 mg. No dizziness."},
                    }
                    for example_id in ids
                ],
            )
            write_jsonl(
                metadata,
                [
                    {
                        "example_id": example_id,
                        "source": {"dataset": "d"},
                        "study": {"reporting_groups": ["d"]},
                    }
                    for example_id in ids
                ],
            )
            conditions = {
                "direct": ("direct", "S: Fever 10 mg. No dizziness.", 3600.0, 0.0),
                "refinement": ("refinement", "S: Fever 10 mg. No dizziness.", 7200.0, 0.0),
                "best_of_n_n2": ("best_of_n", "S: Fever 5 mg.", 7600.0, 0.01),
            }
            generation_rows = []
            score_rows = []
            for example_id in ids:
                for condition, (method, note, gpu_seconds, api_cost) in conditions.items():
                    candidate_id = f"small::{condition}"
                    generation_rows.append(
                        {
                            "example_id": example_id,
                            "model": "small",
                            "method": method,
                            "condition": condition,
                            "candidate_id": candidate_id,
                            "generated_note": note,
                            "gpu_seconds": gpu_seconds,
                            "auxiliary_api_cost_usd": api_cost,
                            "latency_seconds": 1.0,
                            "status": "success",
                        }
                    )
                    score_rows.append(
                        {
                            "example_id": example_id,
                            "candidate_id": candidate_id,
                            "judge_model": "primary-judge",
                            "model_under_test": "small",
                            "method": method,
                            "condition": condition,
                            "unsupported_claim_rate": {
                                "direct": 0.2,
                                "refinement": 0.1,
                                "best_of_n_n2": 0.05,
                            }[condition],
                            "completeness": {
                                "direct": 0.8,
                                "refinement": 0.9,
                                "best_of_n_n2": 0.95,
                            }[condition],
                        }
                    )
            write_jsonl(generated, generation_rows)
            write_jsonl(scores, score_rows)
            evaluate_references(
                inputs_path=inputs,
                targets_path=targets,
                metadata_path=metadata,
                generated_paths=[generated],
                judgment_scores_path=scores,
                output_path=output,
                bootstrap_resamples=100,
            )
            report = json.loads(output.read_text(encoding="utf-8"))
            reference_metrics = {
                row["metric"] for row in report["paired_bootstrap_reference_metrics"]
            }
            self.assertIn("dose_f1", reference_metrics)
            self.assertIn("negation_marker_f1", reference_metrics)
            comparison = report["rq1_closest_best_of_n_to_refinement_by_actual_cost"][0]
            self.assertEqual(comparison["best_of_n_condition"], "best_of_n_n2")
            self.assertTrue(comparison["relative_cost_difference_best_of_n_vs_refinement"] > 0)


class RQ1Tests(unittest.TestCase):
    def test_feedback_and_best_of_n_selection_are_structurally_validated(self) -> None:
        self.assertEqual(
            _feedback_items(
                {
                    "feedback": {
                        "issue": "correct dose",
                        "section": "P",
                        "evidence": "10 mg",
                        "source_turn": "doctor",
                        "action": "correct",
                    }
                }
            )[0]["issue"],
            "correct dose",
        )
        self.assertEqual(
            _select_candidate({"selected_candidate_id": "candidate-1"}, {"candidate-1"}),
            "candidate-1",
        )
        with self.assertRaises(ValueError):
            _select_candidate({"selected_candidate_id": "candidate-9"}, {"candidate-1"})

    def test_hosted_auxiliary_processing_requires_cohort_permission(self) -> None:
        with self.assertRaisesRegex(ValueError, "External processing is disabled"):
            _validate_aux_endpoint(
                base_url="https://api.example.test/v1",
                api_key_env="AUX_TEST_KEY",
                allow_external=True,
                config_external_allowed=False,
                metadata_rows=[{"study": {"external_api_allowed": False}}],
            )

    def test_budget_snapshot_uses_fixed_note_counts_despite_observed_costs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pilot_path = root / "pilot.jsonl"
            output_path = root / "budgets.json"
            ids = [f"dev:{index}" for index in range(40)]
            inputs_path = root / "development.jsonl"
            metadata_path = root / "metadata.jsonl"
            write_jsonl(
                inputs_path,
                [
                    {"example_id": example_id, "conversation": {"raw_text": "Visit."}}
                    for example_id in ids
                ],
            )
            write_jsonl(
                metadata_path,
                [
                    {"example_id": example_id, "study": {"partition": "development"}}
                    for example_id in ids
                ],
            )
            condition_costs = {
                "direct": 0.1,
                "refinement": 0.2,
                "best_of_n_n2": 0.82,
                "best_of_n_n4": 0.405,
                "best_of_n_n8": 0.195,
            }
            rows = [
                {
                    "example_id": example_id,
                    "model": "small-local",
                    "condition": condition,
                    "gpu_seconds": cost * 3600,
                    "auxiliary_api_cost_usd": 0.0,
                    "status": "success",
                    "generated_note": "S: visit",
                }
                for condition, cost in condition_costs.items()
                for example_id in ids
            ]
            write_jsonl(pilot_path, rows)
            manifest = {
                "rq1_runner_version": RQ1_RUNNER_VERSION,
                "budget_basis": "generated_note_count",
                "rq1_manifest_version": RQ1_RUNNER_VERSION,
                "auxiliary_prompt_sha256": {"feedback": "hash", "rerank": "hash"},
                "partition": "development",
                "is_smoke_or_partial": False,
                "input_path": str(inputs_path),
                "input_sha256": sha256_file(inputs_path),
                "metadata_path": str(metadata_path),
                "metadata_sha256": sha256_file(metadata_path),
                "model": "small-local",
                "output_sha256": sha256_file(pilot_path),
                "output_note_count": len(rows),
                "selected_ids_sha256": stable_hash(sorted(ids)),
                "gpu_hour_usd": 1.0,
                "generator_base_url": "http://127.0.0.1:8005/v1",
                "auxiliary_base_url": "https://api.example.test/v1",
                "auxiliary_model": "gpt-6-luna",
                "auxiliary_is_local": False,
                "prompt_version": "test",
                "prompt_sha256_by_id": {"test": "hash"},
                "sampling": {"temperature": 0.8, "max_tokens": 1024, "seed": 282},
                "concurrency": 16,
                "gpu_index": 5,
                "auxiliary_input_usd_per_million": 0.0,
                "auxiliary_output_usd_per_million": 0.0,
            }
            write_json(pilot_path.with_suffix(pilot_path.suffix + ".manifest.json"), manifest)
            result = freeze_rq1_budgets(pilot_path=pilot_path, output_path=output_path)
            frozen = json.loads(output_path.read_text(encoding="utf-8"))
            selected = frozen["selected_budgets"]
            self.assertEqual(len({item["n"] for item in selected}), 3)
            self.assertEqual({item["n"] for item in selected}, {2, 4, 8})
            self.assertEqual([item["n"] for item in selected], [2, 4, 8])
            self.assertEqual(frozen["budget_basis"], "generated_note_count")
            self.assertTrue(all(item["target_cost_usd_per_note"] is None for item in selected))
            self.assertFalse(any(item["matches_refinement_cost_target"] for item in selected))
            self.assertEqual(result["selected_budgets"], selected)

    def test_judge_labels_require_all_expected_ids_and_allowed_values(self) -> None:
        validated = _validate_labels(
            {
                "claim_labels": [{"claim_id": "C1", "label": "supported"}],
                "fact_labels": [{"fact_id": "F1", "label": "fully_included"}],
            },
            [{"fact_id": "F1"}],
            [{"claim_id": "C1"}],
        )
        self.assertEqual(validated["claim_labels"][0]["label"], "supported")
        with self.assertRaises(ValueError):
            _validate_labels(
                {
                    "claim_labels": [{"claim_id": "C2", "label": "supported"}],
                    "fact_labels": [{"fact_id": "F1", "label": "fully_included"}],
                },
                [{"fact_id": "F1"}],
                [{"claim_id": "C1"}],
            )


class AdapterTests(unittest.TestCase):
    def test_aci_empty_speaker_markers_do_not_create_empty_turns(self) -> None:
        raw = "[doctor] First turn. [patient] [doctor] Second turn."
        conversation, turns, dropped = _conversation_and_turns({"dialogue": raw})
        self.assertEqual(conversation, raw)
        self.assertEqual([turn["text"] for turn in turns], ["First turn.", "Second turn."])
        self.assertEqual(dropped, 1)

    def test_aci_json_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "train.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "id": "x1",
                            "dialogue": "Doctor: Hello\nPatient: Pain",
                            "note": "S: pain\nO: none\nA: headache\nP: rest",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            records = load_aci(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source"]["source_split"], "train")
            self.assertEqual(len(records[0]["conversation"]["turns"]), 2)

    def test_primock_textgrid_intervals(self) -> None:
        sample = "\n".join(
            [
                'File type = "ooTextFile"',
                'Object class = "TextGrid"',
                "xmin = 0",
                "xmax = 4",
                "tiers? <exists>",
                "size = 1",
                "item []:",
                "    item [1]:",
                '        class = "IntervalTier"',
                '        name = "Doctor"',
                "        xmin = 0",
                "        xmax = 4",
                "        intervals: size = 2",
                "        intervals [1]:",
                "            xmin = 0",
                "            xmax = 1",
                '            text = ""',
                "        intervals [2]:",
                "            xmin = 1",
                "            xmax = 4",
                '            text = "Take 10 mg."',
            ]
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.TextGrid"
            path.write_text(sample, encoding="utf-8")
            turns = parse_textgrid(path, "Doctor")
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["text"], "Take 10 mg.")
            self.assertEqual(turns[0]["start"], 1.0)

    def test_omi_selection_is_stable_and_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {
                    "dialogue": f"Doctor: visit {i}\nPatient: symptom {i}",
                    "soap": f"S: symptom {i}\nO: none\nA: dx {i}\nP: follow up",
                }
                for i in range(12)
            ]
            (root / "test.json").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            (root / "validation.json").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            first = load_omi(root, seed=8, test_sample_size=5, validation_sample_size=4)
            second = load_omi(root, seed=8, test_sample_size=5, validation_sample_size=4)
            self.assertEqual(
                [r["example_id"] for r in first[0]], [r["example_id"] for r in second[0]]
            )
            self.assertEqual(len(first[1]), 4)
            self.assertTrue(all(r["study"]["partition"] == "development" for r in first[1]))


if __name__ == "__main__":
    unittest.main()
