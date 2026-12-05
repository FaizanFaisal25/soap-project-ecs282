"""Score the 850 notes from the matched concurrency-64 study with Gemini Flash."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from evaluate_qwen4_decoding_study import (
    BASELINE,
    INPUTS,
    METADATA,
    PRIOR,
    PRIOR_RUN,
    SUBSET,
    retry_hosted,
)

from soap_data.evaluation import score_judgments
from soap_data.inference_progress import JournalProgress, _duration
from soap_data.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from soap_data.judging import run_local_judging
from soap_data.providers import GEMINI_FLASH_MODEL, OPENROUTER_URL, load_api_keys
from soap_data.telemetry import configure_endpoint_limit

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = BASELINE / "evaluation"
OUT = ARCHIVE / "gemini_flash_v1"
PHASES = (
    (
        "matched_qwen4",
        500,
        [ARCHIVE / f"{mode}.notes.jsonl" for mode in ("standard", "eagle3")],
        ARCHIVE / "shared.evidence.json",
        False,
    ),
    (
        "other_generators",
        350,
        [PRIOR_RUN / name / "notes.jsonl" for name in ("gemma_e2b", "gemma_e4b", "qwen_8b")],
        PRIOR / "shared.evidence.json",
        True,
    ),
)


def status() -> None:
    now = datetime.now(timezone.utc)
    trackers = [
        (name, JournalProgress(OUT / name / "judging.requests.jsonl", count).read(now))
        for name, count, *_ in PHASES
    ]
    done = sum(row["done"] for _, row in trackers)
    total = sum(row["target"] for _, row in trackers)
    rate = next((row["requests_per_minute"] for _, row in trackers if row["in_flight"]), None)
    eta = (total - done) * 60 / rate if rate and done >= 8 else None
    state_path = OUT / "progress.json"
    state = read_json(state_path) if state_path.exists() else {"stage": "pending"}
    print(f"Gemini 3.8 Flash | {state['stage']} | {done}/{total} | ETA {_duration(eta)}")
    for name, row in trackers:
        print(
            f"{name}: {row['done']}/{row['target']}, {row['in_flight']} active, "
            f"{row['http_errors']} HTTP errors, {row['unresolved_failures']} pending retry"
        )
    print(f"Log: {OUT / 'supervisor.log'}")


def mark_stage(stage: str) -> None:
    print(stage, flush=True)
    write_json(OUT / "progress.json", {"stage": stage})


def provenance(row: dict) -> tuple:
    return (
        row["example_id"],
        row["candidate_id"],
        row["candidate_note_sha256"],
        row["input_sha256"],
        row["evidence_sha256"],
        row["repeat"],
    )


def run(concurrency: int) -> None:
    load_api_keys(ROOT / ".env")
    configure_endpoint_limit(OPENROUTER_URL, concurrency)
    audit = read_json(ARCHIVE / "final_audit.json")
    if not audit["passed"] or read_json(BASELINE / "plan.json")["concurrency"] != 64:
        raise ValueError("Expected the audited concurrency-64 comparison")
    archived_judgments = [ARCHIVE / f"{name}.study_base.jsonl" for name in ("gpt", "deepseek")]
    expected = {provenance(row) for row in read_jsonl(archived_judgments[0])}
    if len(expected) != 850 or expected != {
        provenance(row) for row in read_jsonl(archived_judgments[1])
    }:
        raise ValueError("Existing judges do not cover the same 850 notes and evidence")
    combined = []
    for name, count, notes, evidence, superset in PHASES:
        mark_stage(name)
        output = OUT / name / "judgments.jsonl"
        retry_hosted(
            run_local_judging,
            inputs_path=INPUTS,
            metadata_path=METADATA,
            generated_paths=notes,
            judge_subset_path=SUBSET,
            output_path=output,
            evidence_path=evidence,
            base_url=OPENROUTER_URL,
            model=GEMINI_FLASH_MODEL,
            extractor_model="gpt-6-luna",
            allow_external=True,
            api_key_env="OPENROUTER_API_KEY",
            cohort_config_path=ROOT / "configs/cohort_v1.json",
            api_input_usd_per_million=0.75,
            api_output_usd_per_million=3.75,
            concurrency=concurrency,
            max_tokens=8192,
            timeout=180,
            checkpoint_dir=OUT / name,
            resume=True,
            allow_evidence_superset=superset,
        )
        rows = read_jsonl(output)
        if len(rows) != count or not {provenance(row) for row in rows} <= expected:
            raise ValueError(f"Unexpected judgment coverage for {name}")
        combined.extend(rows)
    if len(combined) != 850 or {provenance(row) for row in combined} != expected:
        raise ValueError("Gemini judgments do not cover the same 850 notes and evidence")
    destination = OUT / "gemini_flash.study_judgments.jsonl"
    write_jsonl(destination, combined)
    scored = score_judgments(
        [*archived_judgments, destination],
        OUT / "judge_scores.json",
        require_full_subset=True,
        judge_subset_path=SUBSET,
    )
    if scored["judge_results"] != 2550:
        raise ValueError("Expected 2,550 comparable ratings across the three judges")
    write_json(
        OUT / "summary.json",
        {
            "judge_model": GEMINI_FLASH_MODEL,
            "reasoning_effort": "low",
            "ratings": len(combined),
            "cost_usd": round(sum(r["judge_api_cost_usd"] for r in combined), 9),
            "input_tokens": sum(r["judge_api_usage"]["input_tokens"] for r in combined),
            "output_tokens": sum(r["judge_api_usage"]["output_tokens"] for r in combined),
            "reported_reasoning_tokens": sum(
                (
                    (r["judge_response_metadata"]["usage_raw"] or {}).get(
                        "completion_tokens_details"
                    )
                    or {}
                ).get("reasoning_tokens", 0)
                or 0
                for r in combined
            ),
            "judgments_sha256": sha256_file(destination),
        },
    )
    mark_stage("completed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    if args.status:
        status()
        return
    if not 1 <= args.concurrency <= 64:
        parser.error("--concurrency must be between 1 and 64")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        run(args.concurrency)
    except Exception:
        mark_stage("failed")
        raise


if __name__ == "__main__":
    main()
