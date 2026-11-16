"""Prompt roles define their task without experiment context or chat history."""

import json
import unittest
from unittest.mock import patch

from soap_data.judging import (
    CLAIM_EXTRACTION_PROMPT,
    FACT_EXTRACTION_PROMPT,
    SHARED_RUBRIC,
    _chat,
)
from soap_data.prompt_context import CLINICAL_TASK_CONTEXT
from soap_data.refinement import feedback_messages, revision_messages
from soap_data.rq1 import FEEDBACK_PROMPT, RERANK_PROMPT, _call_chat


class StandalonePromptTests(unittest.TestCase):
    def test_every_auxiliary_and_evaluator_role_contains_standalone_definitions(self):
        for prompt in (
            FEEDBACK_PROMPT,
            RERANK_PROMPT,
            FACT_EXTRACTION_PROMPT,
            CLAIM_EXTRACTION_PROMPT,
            SHARED_RUBRIC,
        ):
            with self.subTest(prompt=prompt[:50]):
                self.assertIn(CLINICAL_TASK_CONTEXT, prompt)
                self.assertIn("Subjective", prompt)
                self.assertIn("Objective", prompt)
                self.assertIn("JSON", prompt)
        for label in (
            "supported:",
            "contradicted:",
            "absent:",
            "unclear:",
            "unassessable:",
            "fully_included:",
            "partly_included:",
            "missing:",
        ):
            self.assertIn(label, SHARED_RUBRIC)

    def test_feedback_and_revision_builders_supply_all_referenced_material(self):
        conv = "Doctor: Take 10 mg."
        draft = "Plan: Take 20 mg."
        messages = feedback_messages(FEEDBACK_PROMPT, conv, draft)
        spans = json.loads(messages[1]["content"])["source_spans"]
        self.assertEqual(spans["C1"]["text"], conv)
        self.assertEqual(spans["D1"]["text"], draft)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        feedback = [{"issue_id": "I1", "issue": "Use 10 mg."}]
        messages = revision_messages("Use SOAP sections.", conv, draft, feedback)
        for text in (conv, draft, "Use 10 mg."):
            self.assertIn(text, messages[1]["content"])

    def test_auxiliary_and_judge_calls_send_only_current_system_and_user_messages(self):
        response = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "_telemetry": {"request_wall_seconds": 0.1},
        }
        user = json.dumps(
            {
                "conversation": "Doctor: Take 10 mg.",
                "candidate_note": "Plan: Take 10 mg.",
                "conversation_facts": [],
                "candidate_claims": [],
            }
        )
        with patch("soap_data.judging._request_json", return_value=response) as request:
            _chat(
                base_url="https://example.test/v1",
                model="gpt-6-luna",
                system=SHARED_RUBRIC,
                user=user,
                timeout=1,
                max_tokens=4096,
                local=False,
                api_key_env="UNSET",
            )
            self.assertEqual(
                request.call_args.kwargs["payload"]["messages"],
                [{"role": "system", "content": SHARED_RUBRIC}, {"role": "user", "content": user}],
            )
        with patch("soap_data.rq1.request_chat", return_value=response) as request:
            messages = feedback_messages(FEEDBACK_PROMPT, "Doctor: Take 10 mg.", "Take 20 mg.")
            _call_chat(
                base_url="https://example.test/v1",
                model="gpt-6-luna",
                messages=messages,
                temperature=0,
                max_tokens=2048,
                seed=None,
                timeout=1,
                api_key_env="UNSET",
                local=False,
                json_mode=True,
            )
            self.assertEqual(request.call_args.kwargs["payload"]["messages"], messages)
