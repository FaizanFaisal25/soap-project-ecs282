import unittest

from soap_data.refinement import feedback_sources, validate_feedback_references


class RefinementContractTests(unittest.TestCase):
    def test_references_resolve_to_exact_source_and_keep_draft_evidence_distinct(self):
        conv = "Doctor: Reduce to 10 mg.\nPatient: No chest pain."
        draft = "The patient has chest pain and smokes."
        items = validate_feedback_references(
            {
                "feedback": [
                    {
                        "issue_id": "I1",
                        "section": "S",
                        "action": "correct",
                        "issue": "Patient denies pain.",
                        "evidence_id": "C2",
                    },
                    {
                        "issue_id": "I2",
                        "section": "S",
                        "action": "remove",
                        "issue": "Smoking is undocumented.",
                        "evidence_id": "D1",
                    },
                ]
            },
            conv,
            draft,
        )
        self.assertEqual(items[0]["evidence"], "Patient: No chest pain.")
        self.assertTrue(items[0]["evidence_matches_conversation"])
        self.assertEqual(items[1]["evidence"], draft)
        self.assertEqual(items[1]["evidence_source"], "draft")
        self.assertFalse(items[1]["evidence_matches_conversation"])

    def test_unknown_reference_and_fabricated_quote_are_rejected(self):
        base = {
            "issue_id": "I1",
            "section": "P",
            "action": "correct",
            "issue": "Use 10 mg.",
            "evidence_id": "C1",
        }
        for update in ({"evidence_id": "C999"}, {"evidence": "Use 20 mg."}, {"evidence_id": "D1"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_feedback_references(
                    {"feedback": [{**base, **update}]}, "Use 10 mg.", "Use 20 mg."
                )

    def test_indexing_keeps_long_turns_contiguous_and_source_exact(self):
        conversation = "Doctor: " + ("A medication statement. " * 100) + "\nPatient: Okay."
        for source in feedback_sources(conversation, "A note.").values():
            text = conversation if source["source"] == "conversation" else "A note."
            self.assertIn(source["text"], text)
            self.assertLessEqual(len(source["text"]), 300)

    def test_incidental_issue_numbering_is_canonicalized_without_losing_items(self):
        item = {
            "issue_id": "I1",
            "section": "S",
            "action": "remove",
            "issue": "Unsupported.",
            "evidence_id": "D1",
        }
        result = validate_feedback_references({"feedback": [item, item]}, "source", "draft")
        self.assertEqual([r["issue_id"] for r in result], ["I1", "I2"])
        self.assertEqual(result[1]["provider_issue_id"], "I1")
        self.assertEqual(len(result), 2)


class ReadinessGateTests(unittest.TestCase):
    def test_full_run_rejects_missing_failed_and_stale_reports(self):
        import tempfile
        from pathlib import Path

        from soap_data.inference_plan import validate_auxiliary_readiness
        from soap_data.io import write_json

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {
                "auxiliary": {
                    "model": "gpt-6-luna",
                    "base_url": "https://api.openai.com/v1",
                    "readiness_report": "readiness.json",
                }
            }
            with self.assertRaisesRegex(ValueError, "required"):
                validate_auxiliary_readiness(root, plan)
            write_json(
                root / "readiness.json",
                {"workflow_checks_passed": False},
            )
            with self.assertRaisesRegex(ValueError, "parsing/transport"):
                validate_auxiliary_readiness(root, plan)
            write_json(
                root / "readiness.json",
                {"workflow_checks_passed": True, "prompt_sha256": {}},
            )
            with self.assertRaisesRegex(ValueError, "prompts differ"):
                validate_auxiliary_readiness(root, plan)

    def test_quality_findings_do_not_block_valid_workflow(self):
        import tempfile
        from pathlib import Path

        import soap_data.refinement as contract
        from soap_data.inference_plan import validate_auxiliary_readiness
        from soap_data.io import sha256_file, stable_hash, write_json
        from soap_data.rq1 import FEEDBACK_PROMPT, RERANK_PROMPT

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            auxiliary = {
                "model": "gpt-6-luna",
                "base_url": "https://api.openai.com/v1",
                "readiness_report": "readiness.json",
            }
            report = {
                "workflow_checks_passed": True,
                "all_checks_passed": False,
                "unresolved_findings": ["Student did not fully apply feedback"],
                "quality_findings": ["Unsupported claim retained"],
                "prompt_sha256": {
                    "feedback": stable_hash(FEEDBACK_PROMPT),
                    "revision": stable_hash(contract.REVISION_INSTRUCTIONS),
                    "reranking": stable_hash(RERANK_PROMPT),
                },
                "refinement_contract_sha256": sha256_file(Path(contract.__file__)),
                "model": auxiliary["model"],
                "base_url": auxiliary["base_url"],
            }
            write_json(root / "readiness.json", report)
            validate_auxiliary_readiness(root, {"auxiliary": auxiliary})
            report["workflow_checks_passed"] = False
            write_json(root / "readiness.json", report)
            with self.assertRaisesRegex(ValueError, "parsing/transport"):
                validate_auxiliary_readiness(root, {"auxiliary": auxiliary})
