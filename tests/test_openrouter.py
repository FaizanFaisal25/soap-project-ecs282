import unittest
from unittest.mock import patch

from soap_data.judging import _chat
from soap_data.providers import (
    LLAMA_PROVIDER_ROUTES,
    OPENROUTER_URL,
    hosted_options,
    validate_reasoning_off,
)


class OpenRouterTests(unittest.TestCase):
    def test_reasoning_is_disabled_not_merely_hidden_and_provider_is_pinned(self):
        options = hosted_options(OPENROUTER_URL, "deepseek/deepseek-v4.1-flash-1017")
        self.assertEqual(options["reasoning"], {"enabled": False})
        self.assertEqual(options["provider"]["only"], ["deepinfra/fp8"])
        self.assertTrue(options["provider"]["require_parameters"])
        self.assertFalse(options["provider"]["allow_fallbacks"])
        self.assertNotIn("reasoning_effort", options)
        llama = hosted_options(OPENROUTER_URL, "meta-llama/llama-3.3-70b-instruct")
        self.assertNotIn("reasoning", llama)
        self.assertEqual(llama["provider"]["only"], LLAMA_PROVIDER_ROUTES)
        self.assertEqual(llama["provider"]["order"], LLAMA_PROVIDER_ROUTES)
        self.assertTrue(llama["provider"]["allow_fallbacks"])
        self.assertTrue(llama["provider"]["require_parameters"])
        self.assertEqual(llama["provider"]["max_price"], {"prompt": 0.75, "completion": 0.75})

    def test_reasoning_tokens_or_content_cannot_be_silently_accepted(self):
        for response in (
            {"usage": {"completion_tokens_details": {"reasoning_tokens": 3}}},
            {"choices": [{"message": {"reasoning": "thinking"}}]},
            {"choices": [{"message": {"reasoning_details": [{"text": "thinking"}]}}]},
        ):
            with self.subTest(response=response), self.assertRaisesRegex(ValueError, "reasoning"):
                validate_reasoning_off(response, OPENROUTER_URL)
        validate_reasoning_off(
            {"usage": {"completion_tokens_details": {"reasoning_tokens": 0}}}, OPENROUTER_URL
        )

    def test_judge_payload_and_provider_metadata(self):
        response = {
            "id": "or-test",
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": "DeepInfra",
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 4,
                "cost": 0.001,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
        metadata = {}
        with patch("soap_data.judging._request_json", return_value=response) as request:
            _chat(
                base_url=OPENROUTER_URL,
                model="deepseek/deepseek-v4.1-flash-1017",
                system="test",
                user="test",
                timeout=1,
                max_tokens=4096,
                local=False,
                api_key_env="UNSET",
                response_metadata=metadata,
            )
            payload = request.call_args.kwargs["payload"]
            self.assertEqual(payload["max_tokens"], 4096)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(payload["reasoning"], {"enabled": False})
            self.assertEqual(metadata["provider"], "DeepInfra")
            self.assertEqual(metadata["usage_raw"]["cost"], 0.001)
            self.assertGreaterEqual(metadata["latency_seconds"], 0)

    def test_cli_profiles_load_only_key_names_and_select_correct_judge(self):
        import io
        import json
        import os
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        from soap_data.cli import main

        profiles = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/judge_profiles.json").read_text()
        )
        for name in ("llama", "deepseek"):
            with self.subTest(profile=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "configs").mkdir()
                (root / "configs/judge_profiles.json").write_text(json.dumps(profiles))
                (root / ".env").write_text(
                    'OPENROUTER_API_KEY="fake-test-key"\nIGNORED_VALUE=other\n'
                )
                argv = [
                    "soap-data",
                    "judge",
                    "--project-root",
                    str(root),
                    "--profile",
                    name,
                    "--generated",
                    "notes.jsonl",
                    "--output",
                    "out.jsonl",
                ]
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch("sys.argv", argv),
                    patch("soap_data.cli.run_local_judging", return_value={}) as judge,
                    redirect_stdout(io.StringIO()),
                ):
                    main()
                    kwargs = judge.call_args.kwargs
                    self.assertEqual(kwargs["model"], profiles["profiles"][name]["model"])
                    self.assertEqual(kwargs["base_url"], OPENROUTER_URL)
                    self.assertEqual(kwargs["api_key_env"], "OPENROUTER_API_KEY")
                    self.assertEqual(os.environ["OPENROUTER_API_KEY"], "fake-test-key")
                    self.assertNotIn("IGNORED_VALUE", os.environ)
                    self.assertFalse(kwargs["allow_external"])
