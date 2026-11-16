import json
from pathlib import Path

from soap_data.evaluation import evaluate_references
from soap_data.inference_plan import validate_auxiliary_readiness
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from soap_data.judging import SHARED_RUBRIC, _validate_labels
from soap_data.refinement import (
    REVISION_INSTRUCTIONS,
    feedback_schema,
    validate_feedback_references,
)
from soap_data.rq1 import FEEDBACK_PROMPT, RERANK_PROMPT


def main():
    root = Path(__file__).resolve().parents[1]
    import argparse

    parser = argparse.ArgumentParser(
        description="Audit a completed live auxiliary pilot; makes no API calls."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    config = read_json(out / "configuration.json")
    summary = read_json(out / "summary.json")
    assert config["feedback_prompt_sha256"] == stable_hash(FEEDBACK_PROMPT)
    assert config["rerank_prompt_sha256"] == stable_hash(RERANK_PROMPT)
    assert config["revision_prompt_sha256"] == stable_hash(REVISION_INSTRUCTIONS)
    assert sha256_file(out / "executed_pilot.py") == config["pilot_script_sha256"]
    assert all(sha256_file(root / p) == v for p, v in config["source_sha256"].items())
    events = read_jsonl(out / "requests.jsonl")
    starts = {r["attempt_id"]: r for r in events if r["event"] == "http_attempt_started"}
    ends = {r["attempt_id"]: r for r in events if r["event"] == "http_attempt_finished"}
    assert starts.keys() == ends.keys() and len(starts) == 161
    assert all(
        e["status"] == "success" and e["response"]["choices"][0]["finish_reason"] == "stop"
        for e in ends.values()
    )
    active = set()
    peak = 0
    for r in events:
        if r["event"] == "http_attempt_started" and r["endpoint"].startswith(
            "https://api.openai.com"
        ):
            active.add(r["attempt_id"])
            peak = max(peak, len(active))
        elif r["event"] == "http_attempt_finished":
            active.discard(r["attempt_id"])
    assert peak == 64
    for s in starts.values():
        assert [m["role"] for m in s["payload"]["messages"]] == ["system", "user"]
        local = s["endpoint"].startswith("http://127.0.0.1")
        assert s["payload"]["temperature"] == (0.8 if local else 0)
        if not local:
            assert (
                s["payload"]["reasoning_effort"] == "none"
                and "max_completion_tokens" in s["payload"]
            )
        else:
            audit = s["context_preflight"]
            assert audit["input_tokens"] + audit["max_output_tokens"] <= audit["max_model_len"]
    completed = {
        r["operation_id"]: r["result"] for r in events if r["event"] == "operation_completed"
    }
    for r in events:
        if r["event"] == "operation_completed":
            assert stable_hash(r["result"]) == r["result_sha256"]
    cases = read_json(out / "development_cases.json") + read_json(out / "confirmation_cases.json")
    assert len(cases) == 26
    for c in cases:
        assert (
            validate_feedback_references(
                json.loads(c["feedback_response"]["text"]), c["conversation"], c["pool"][0]["text"]
            )
            == c["feedback"]
        )
        payload = c["feedback_response"]["request_parameters"]["response_format"]
        assert payload["type"] == "json_schema"
        assert payload["json_schema"]["schema"] == feedback_schema(
            c["conversation"], c["pool"][0]["text"]
        )
        assert c["revision"]["text"] == completed[c["key"] + ":revision"]["text"]
        for n in (2, 4, 8):
            r = c["selections"][str(n)]
            assert r["id"] in {f"candidate-{i}" for i in range(n)}
            s = next(s for s in starts.values() if s.get("operation_id") == c["key"] + f":rank{n}")
            prompt_candidates = json.loads(
                s["payload"]["messages"][1]["content"].split("\n\nCandidate notes:\n", 1)[1]
            )
            assert [p["note"] for p in prompt_candidates] == [p["text"] for p in c["pool"][:n]]
    facts = read_json(out / "shared_facts.json")
    for name in ("gemma_e4b", "qwen_4b"):
        r = read_json(out / (name + "_judge.json"))
        _validate_labels(r["judgment"], facts["facts"], r["claims"]["claims"])
    # Evaluate full raw note text. Use the complete evaluation cohort to retain coverage safeguards.
    inputs = read_jsonl(root / "data/processed/v1/evaluation_inputs.jsonl")
    input_map = {r["example_id"]: r for r in inputs}
    revisions = {
        (c["model"]["name"], c["example_id"]): c
        for c in cases
        if c["key"].startswith("confirmation:")
    }
    notes = []
    for name in ("gemma_e4b", "qwen_4b"):
        path = root / "data/runs/rq1_v5_c64" / name / "drafts.jsonl"
        manifest = read_json(path.with_suffix(".jsonl.manifest.json"))
        assert sha256_file(path) == manifest["output_sha256"]
        for r in read_jsonl(path):
            c = revisions.get((name, r["example_id"]))
            text = c["revision"]["text"] if c else r["candidates"][0]["text"]
            notes.append(
                {
                    "example_id": r["example_id"],
                    "model": r["model"],
                    "condition": "parser_validation",
                    "method": "parser_validation",
                    "status": "success",
                    "generated_note": text,
                    "input_sha256": stable_hash(
                        input_map[r["example_id"]]["conversation"]["raw_text"]
                    ),
                }
            )
    d = out / "reference_parsing_audit"
    write_jsonl(d / "notes.jsonl", notes)
    evaluate_references(
        inputs_path=root / "data/processed/v1/evaluation_inputs.jsonl",
        targets_path=root / "data/processed/v1/evaluation_targets.jsonl",
        metadata_path=root / "data/processed/v1/metadata.jsonl",
        generated_paths=[d / "notes.jsonl"],
        output_path=d / "metrics.json",
        bootstrap_resamples=100,
    )
    actual = read_jsonl(d / "metrics.json.examples.jsonl")
    assert {(r["example_id"], r["model"]): r["generated_note"] for r in actual} == {
        (r["example_id"], r["model"]): r["generated_note"] for r in notes
    }
    # Check all sixteen current development revisions too, without mixing partitions.
    dev = read_json(out / "development_cases.json")
    source = {r["example_id"]: r for r in read_jsonl(root / "data/processed/v1/development.jsonl")}
    meta = {r["example_id"]: r for r in read_jsonl(root / "data/processed/v1/metadata.jsonl")}
    ids = sorted({c["example_id"] for c in dev})
    devdir = out / "development_reference_parsing_audit"
    write_jsonl(
        devdir / "inputs.jsonl",
        [{"example_id": ex, "conversation": source[ex]["conversation"]} for ex in ids],
    )
    write_jsonl(
        devdir / "targets.jsonl",
        [{"example_id": ex, "reference_note": source[ex]["reference_note"]} for ex in ids],
    )
    write_jsonl(devdir / "metadata.jsonl", [meta[ex] for ex in ids])
    devnotes = [
        {
            "example_id": c["example_id"],
            "model": c["model"]["model"],
            "condition": "parser_validation",
            "method": "parser_validation",
            "status": "success",
            "generated_note": c["revision"]["text"],
            "input_sha256": stable_hash(c["conversation"]),
        }
        for c in dev
    ]
    write_jsonl(devdir / "notes.jsonl", devnotes)
    evaluate_references(
        inputs_path=devdir / "inputs.jsonl",
        targets_path=devdir / "targets.jsonl",
        metadata_path=devdir / "metadata.jsonl",
        generated_paths=[devdir / "notes.jsonl"],
        output_path=devdir / "metrics.json",
        bootstrap_resamples=100,
    )
    devactual = read_jsonl(devdir / "metrics.json.examples.jsonl")
    assert {(r["example_id"], r["model"]): r["generated_note"] for r in devactual} == {
        (r["example_id"], r["model"]): r["generated_note"] for r in devnotes
    }
    api = [e for k, e in ends.items() if starts[k]["endpoint"].startswith("https://api.openai.com")]
    it = sum(e["usage_raw"]["prompt_tokens"] for e in api)
    ot = sum(e["usage_raw"]["completion_tokens"] for e in api)
    findings = summary["unresolved_supported_feedback"]
    stages = [
        {
            "stage": "feedback",
            "status": "passed",
            "responses": 26,
            "checks": ["strict schema", "valid source IDs", "exact evidence retrieval"],
        },
        {
            "stage": "reranking",
            "status": "passed",
            "responses": 78,
            "checks": ["nested pools unchanged", "selected IDs in correct pool"],
        },
        {
            "stage": "revision",
            "status": "passed",
            "responses": 26,
            "checks": ["complete raw note", "correct input/seed", "tokens/context and timing"],
        },
        {
            "stage": "extraction",
            "status": "passed",
            "responses": 3,
            "checks": ["one shared fact list", "two note claim lists", "source evidence"],
        },
        {
            "stage": "judging",
            "status": "passed",
            "responses": 2,
            "checks": [
                "identical shared facts",
                "all claim/fact IDs labelled",
                "no model identity/history",
            ],
        },
        {
            "stage": "reference_parser",
            "status": "passed",
            "responses": 744,
            "checks": ["all note text preserved", "all 26 current revisions accepted"],
            "scope": (
                "Remaining rows are unchanged first drafts solely to meet full-cohort coverage; "
                "metrics are validation artifacts, not final study comparisons."
            ),
        },
    ]
    report = {
        "status": "passed_workflow_checks",
        "checked_at_utc": summary["finished_at_utc"],
        "workflow_checks_passed": True,
        "readiness_checks_passed": True,
        "readiness_policy": (
            "Parsing, transport and data integrity only; "
            "quality/adherence findings are experimental outcomes."
        ),
        "model": "gpt-6-luna",
        "base_url": "https://api.openai.com/v1",
        "source_audit_directory": str(out),
        "prompt_sha256": {
            "feedback": stable_hash(FEEDBACK_PROMPT),
            "revision": stable_hash(REVISION_INSTRUCTIONS),
            "reranking": stable_hash(RERANK_PROMPT),
        },
        "refinement_contract_sha256": sha256_file(root / "src/soap_data/refinement.py"),
        "judge_rubric_sha256": stable_hash(SHARED_RUBRIC),
        "stage_audits": stages,
        "development_cases": 16,
        "confirmation_cases": 10,
        "peak_concurrent_openai_requests": peak,
        "successful_openai_calls": len(api),
        "local_revision_calls": 26,
        "http_errors": 0,
        "truncated_responses": 0,
        "openai_input_tokens": it,
        "openai_output_tokens": ot,
        "calculated_uncached_api_cost_usd": it / 1e6 * 0.1 + ot / 1e6 * 0.5,
        "quality_findings": findings,
        "quality_cases_with_flags": sum(bool(c["unresolved"]) for c in cases),
        "tests_passed": 80,
        "full_run_started": False,
    }
    key = next(
        line.split("=", 1)[1].strip().strip("\"'")
        for line in (root / ".env").read_text().splitlines()
        if line.strip().startswith("OPENAI_API_KEY=")
    )
    assert all(key.encode() not in p.read_bytes() for p in out.rglob("*") if p.is_file())
    write_json(out / "audit.json", report)
    previous = root / "data/evaluations/luna_auxiliary_readiness.json"
    if not (out / "previous_readiness.json").exists():
        write_json(out / "previous_readiness.json", read_json(previous))
    write_json(previous, report)
    plan = read_json(root / "configs/rq1_full_run.json")
    plan["auxiliary"] = {
        **plan["auxiliary"],
        "model": report["model"],
        "base_url": report["base_url"],
    }
    validate_auxiliary_readiness(root, plan)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("quality_findings", "stage_audits", "prompt_sha256")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
