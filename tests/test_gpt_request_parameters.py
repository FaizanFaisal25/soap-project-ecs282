"""Provider-specific completion limits must reach the actual transport payload."""

import unittest
from unittest.mock import patch

from soap_data.judging import _chat
from soap_data.rq1 import _call_chat


class GptRequestParameterTests(unittest.TestCase):
    def test_auxiliary_gpt_uses_completion_limit_and_local_keeps_max_tokens(self):
        response = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "_telemetry": {"request_wall_seconds": 0.1},
        }
        for local, model, expected in (
            (False, "gpt-6-luna", "max_completion_tokens"),
            (True, "Qwen/Qwen3-4B", "max_tokens"),
        ):
            with (
                self.subTest(model=model),
                patch("soap_data.rq1.request_chat", return_value=response) as chat,
            ):
                _call_chat(
                    base_url="https://example.test/v1",
                    model=model,
                    messages=[{"role": "user", "content": "test"}],
                    temperature=0,
                    max_tokens=256,
                    seed=None,
                    timeout=1,
                    api_key_env="UNSET",
                    local=local,
                )
                payload = chat.call_args.kwargs["payload"]
                self.assertEqual(payload[expected], 256)
                self.assertNotIn("max_tokens" if not local else "max_completion_tokens", payload)
                if not local:
                    self.assertEqual(payload["reasoning_effort"], "none")

    def test_judge_gpt_and_other_providers_use_their_correct_limit_fields(self):
        response = {
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        for model, expected in (
            ("gpt-6-luna", "max_completion_tokens"),
            ("deepseek/deepseek-v4.1-flash-1017", "max_tokens"),
        ):
            with (
                self.subTest(model=model),
                patch("soap_data.judging._request_json", return_value=response) as chat,
            ):
                _chat(
                    base_url="https://example.test/v1",
                    model=model,
                    system="test",
                    user="test",
                    timeout=1,
                    max_tokens=4096,
                    local=False,
                    api_key_env="UNSET",
                )
                payload = chat.call_args.kwargs["payload"]
                self.assertEqual(payload[expected], 4096)
                self.assertNotIn(
                    "max_tokens"
                    if expected == "max_completion_tokens"
                    else "max_completion_tokens",
                    payload,
                )
