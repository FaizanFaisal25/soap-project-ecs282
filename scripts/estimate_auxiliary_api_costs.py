"""Estimate the same standard feedback/reranking workload at each provider's rates."""

import json
from pathlib import Path

import tiktoken

from soap_data.generation import _select_prompt
from soap_data.io import read_json, read_jsonl, write_json
from soap_data.refinement import feedback_messages, feedback_schema
from soap_data.rq1 import FEEDBACK_PROMPT, RERANK_PROMPT


def main():
    root = Path(__file__).resolve().parents[1]
    enc = tiktoken.get_encoding("o200k_base")
    inputs = {
        r["example_id"]: r["conversation"]["raw_text"]
        for r in read_jsonl(root / "data/processed/v1/evaluation_inputs.jsonl")
    }
    metadata = {r["example_id"]: r for r in read_jsonl(root / "data/processed/v1/metadata.jsonl")}
    estimates = {"feedback": 0, "reranking": 0}
    for model in ("gemma_e4b", "qwen_4b"):
        for row in read_jsonl(root / "data/runs/rq1_v5_c64" / model / "drafts.jsonl"):
            ex = row["example_id"]
            conv = inputs[ex]
            draft = row["candidates"][0]["text"]
            src = metadata[ex]["source"]
            _, system = _select_prompt(
                src["dataset"], src.get("dataset_metadata", {}).get("subset")
            )
            messages = feedback_messages(FEEDBACK_PROMPT, conv, draft)
            estimates["feedback"] += 12 + sum(
                len(enc.encode(m["content"], disallowed_special=())) for m in messages
            )
            estimates["feedback"] += len(
                enc.encode(
                    json.dumps(feedback_schema(conv, draft), ensure_ascii=False),
                    disallowed_special=(),
                )
            )
            for n in (2, 4, 8):
                candidates = [
                    {"candidate_id": p["candidate_id"], "note": p["text"]}
                    for p in row["candidates"][:n]
                ]
                user = (
                    "Dataset-specific note instructions:\n"
                    + system
                    + "\n\nConversation:\n"
                    + conv
                    + "\n\nCandidate notes:\n"
                    + json.dumps(candidates, ensure_ascii=False)
                )
                estimates["reranking"] += (
                    12
                    + len(enc.encode(RERANK_PROMPT, disallowed_special=()))
                    + len(enc.encode(user, disallowed_special=()))
                )
    rates = {"gpt-6-luna": {"provider": "OpenAI", "input": 0.1, "output": 0.5}}
    for profile in read_json(root / "configs/judge_profiles.json")["profiles"].values():
        rates[profile["model"]] = {
            "provider": profile["provider"],
            "input": profile["input_usd_per_million"],
            "output": profile["output_usd_per_million"],
        }
    result = {
        "scope": (
            "Standard decoding, both main generators; hypothetical auxiliary substitutions. "
            "The proposal still uses GPT-6 Luna."
        ),
        "calls": {"feedback": 728, "reranking": 2184, "total": 2912},
        "estimated_input_tokens": estimates,
        "output_assumptions": {"feedback_tokens_per_call": 512, "rerank_tokens_per_call": 20},
        "tokenizer": (
            "o200k_base proxy for all models, including serialized feedback schema and "
            "12 framing tokens per request; actual tokenizers/usage differ."
        ),
        "excluded": [
            "retries",
            "development tests",
            "GPU costs",
            "cache/batch discounts",
            "OpenRouter credit purchase fees",
        ],
        "api_requests_made": 0,
        "rates_checked_date": "2026-11-15",
        "rows": [],
    }
    for model, rate in rates.items():
        feedback = estimates["feedback"] / 1e6 * rate["input"] + 728 * 512 / 1e6 * rate["output"]
        rank = estimates["reranking"] / 1e6 * rate["input"] + 2184 * 20 / 1e6 * rate["output"]
        capped = (
            sum(estimates.values()) / 1e6 * rate["input"]
            + (728 * 2048 + 2184 * 256) / 1e6 * rate["output"]
        )
        result["rows"].append(
            {
                "model": model,
                **rate,
                "feedback_usd": feedback,
                "reranking_usd": rank,
                "standard_auxiliary_usd": feedback + rank,
                "at_configured_output_caps_usd": capped,
                "full_study_judge_935_calls_usd_at_6k_in_2k_out": 935
                * (6000 * rate["input"] + 2000 * rate["output"])
                / 1e6,
            }
        )
    write_json(root / "data/evaluations/auxiliary_cost_comparison_20261115.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
