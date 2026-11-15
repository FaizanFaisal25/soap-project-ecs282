"""Local, structured claim/fact extraction and shared-rubric judging.

This is the executable development path. The proposal's external judges can use the
same JSON contract later, after dataset/API terms are explicitly cleared.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .evaluation import JUDGE_CLAIM_LABELS, JUDGE_FACT_LABELS, validate_judge_record
from .generation import (
    DEFAULT_BASE_URL,
    _discover_model,
    _message_text,
    _request_json,
    _validate_local_url,
)
from .io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from .runtime import token_usage, validate_number

EXTRACTOR_VERSION = "shared-conversation-facts-v1"
CLAIM_EXTRACTOR_VERSION = "note-claims-v1"
RUBRIC_VERSION = "doclens-adapted-shared-v1"
EVIDENCE_VERSION = 2

FACT_EXTRACTION_PROMPT = """Extract the clinically important facts explicitly stated in this
conversation.
This is evidence preparation, not medical advice. Do not add inferences or facts from outside the
conversation. Include symptoms, medication and dose, relevant history, results/measurements,
clinician assessment, and agreed plans. Preserve negation, uncertainty, speaker attribution, and
whether an action is planned or completed. Return only valid JSON with this schema:
{"facts":[{"fact_id":"F1","category":"symptom|medication|history|result|assessment|plan|other",
"fact":"...","speaker":"doctor|patient|other|unclear","polarity":"present|negated|uncertain",
"action_status":"planned|completed|not_applicable|unclear","evidence":"short exact source span"}]}
Use sequential IDs and an empty array only if no facts can be extracted."""

CLAIM_EXTRACTION_PROMPT = """Extract atomic, clinically meaningful claims made by this candidate
note. Do not decide whether they are true. Keep medication, dose, negation, attribution, and planned
versus
completed actions distinct. Return only valid JSON with this schema:
{"claims":[{"claim_id":"C1","section":"...","claim":"..."}]}
Use sequential IDs and an empty array only if the note has no assessable claims."""

SHARED_RUBRIC = """Evaluate only evidence support and conversation-fact coverage, not medical
correctness. For each claim, compare it with the conversation and the shared extracted fact list.
Label exactly one: supported, contradicted, absent, unclear, or unassessable. A claim is
contradicted when the conversation
states the opposite; absent when the conversation provides no support; unclear when attribution or
meaning cannot be resolved; unassessable only when the claim itself cannot be evaluated. Preserve
dose,
negation, speaker attribution, and planned-versus-completed distinctions.
For each extracted conversation fact, label exactly one: fully_included, partly_included, missing,
unclear, or unassessable. Only fully_included counts as complete. Mark a fact unassessable only if
the
source conversation itself is unclear. Do not penalize the note for not including unrelated
conversation.
Return JSON only, with IDs preserved exactly and this schema:
{"claim_labels":[{"claim_id":"C1","label":"supported|contradicted|absent|unclear|unassessable"}],
"fact_labels":[{"fact_id":"F1","label":"fully_included|partly_included|missing|unclear|unassessable"}]}
Include one label for every supplied claim and fact, in the supplied order. Do not include a summary
or
explanation outside the JSON object."""


def _json_object(text: str) -> dict[str, Any]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        candidate = candidate.removeprefix("json").strip()
    start = candidate.find("{")
    if start < 0:
        raise ValueError("Model response did not contain a JSON object")
    result, _ = json.JSONDecoder().raw_decode(candidate[start:])
    if not isinstance(result, dict):
        raise ValueError("Model response JSON must be an object")
    return result


def _token_cost(usage: dict[str, int], input_rate: float, output_rate: float) -> float:
    return (
        usage.get("input_tokens", 0) * input_rate / 1_000_000
        + usage.get("output_tokens", 0) * output_rate / 1_000_000
    )


def _sum_usage(records: dict[str, dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(record.get("usage", {}).get(key, 0) for record in records.values())
        for key in ("input_tokens", "output_tokens")
    }


def _combine_usage(*usages: dict[str, int]) -> dict[str, int]:
    return {
        key: sum(usage.get(key, 0) for usage in usages) for key in ("input_tokens", "output_tokens")
    }


def _chat(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    timeout: float,
    max_tokens: int,
    local: bool,
    api_key_env: str,
) -> tuple[str, dict[str, int]]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    if local:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = "none"
    response = _request_json(
        f"{base_url}/chat/completions",
        payload=payload,
        timeout=timeout,
        api_key_env=api_key_env,
    )
    usage = token_usage(response.get("usage"))
    return _message_text(response)[0], usage


def _extract_facts(
    conversation: str,
    *,
    base_url: str,
    model: str,
    timeout: float,
    local: bool,
    api_key_env: str,
) -> dict[str, Any]:
    response_text, usage = _chat(
        base_url=base_url,
        model=model,
        system=FACT_EXTRACTION_PROMPT,
        user="Conversation:\n" + conversation,
        timeout=timeout,
        max_tokens=4096,
        local=local,
        api_key_env=api_key_env,
    )
    if not local and not any(usage.values()):
        raise ValueError("Hosted fact extractor response omitted token usage")
    data = _json_object(response_text)
    facts = data.get("facts")
    if facts is None and data.get("fact"):
        facts = [data]
    if not isinstance(facts, list):
        raise ValueError("Fact extractor response must contain a facts array")
    for i, fact in enumerate(facts, 1):
        if (
            not isinstance(fact, dict)
            or not isinstance(fact.get("fact"), str)
            or not fact["fact"].strip()
        ):
            raise ValueError(f"Fact {i} is missing required text")
        fact["fact_id"] = f"F{i}"
    return {"facts": facts, "usage": usage}


def _extract_claims(
    note: str,
    *,
    base_url: str,
    model: str,
    timeout: float,
    local: bool,
    api_key_env: str,
) -> dict[str, Any]:
    response_text, usage = _chat(
        base_url=base_url,
        model=model,
        system=CLAIM_EXTRACTION_PROMPT,
        user="Candidate note:\n" + note,
        timeout=timeout,
        max_tokens=4096,
        local=local,
        api_key_env=api_key_env,
    )
    if not local and not any(usage.values()):
        raise ValueError("Hosted claim extractor response omitted token usage")
    data = _json_object(response_text)
    claims = data.get("claims")
    if claims is None and data.get("claim"):
        claims = [data]
    if not isinstance(claims, list):
        raise ValueError("Claim extractor response must contain a claims array")
    for i, claim in enumerate(claims, 1):
        if (
            not isinstance(claim, dict)
            or not isinstance(claim.get("claim"), str)
            or not claim["claim"].strip()
        ):
            raise ValueError(f"Claim {i} is missing required text")
        claim["claim_id"] = f"C{i}"
    return {"claims": claims, "usage": usage}


def _validate_labels(
    labels: dict[str, Any], facts: list[dict[str, Any]], claims: list[dict[str, Any]]
) -> dict[str, list[dict[str, str]]]:
    claim_labels, fact_labels = labels.get("claim_labels"), labels.get("fact_labels")
    if not isinstance(claim_labels, list) or not isinstance(fact_labels, list):
        raise ValueError("Judge response must contain claim_labels and fact_labels arrays")
    expected_claims = [claim["claim_id"] for claim in claims]
    expected_facts = [fact["fact_id"] for fact in facts]
    for entries, expected, allowed, key in (
        (claim_labels, expected_claims, JUDGE_CLAIM_LABELS, "claim_id"),
        (fact_labels, expected_facts, JUDGE_FACT_LABELS, "fact_id"),
    ):
        if not all(isinstance(entry, dict) for entry in entries):
            raise ValueError(f"Judge {key} labels must be objects")
        if [entry.get(key) for entry in entries] != expected:
            raise ValueError(f"Judge did not return each {key} once in the requested order")
        if any(
            not isinstance(entry.get("label"), str) or entry["label"] not in allowed
            for entry in entries
        ):
            raise ValueError(f"Judge returned an invalid label for {key}")
    return {"claim_labels": claim_labels, "fact_labels": fact_labels}


def run_local_judging(
    *,
    inputs_path: Path,
    metadata_path: Path,
    generated_paths: list[Path],
    judge_subset_path: Path,
    output_path: Path,
    evidence_path: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model: str | None = None,
    extractor_model: str | None = None,
    allow_external: bool = False,
    api_key_env: str = "AUX_API_KEY",
    cohort_config_path: Path | None = None,
    api_input_usd_per_million: float = 0.0,
    api_output_usd_per_million: float = 0.0,
    prepare_only: bool = False,
    concurrency: int = 8,
    repeats: int = 1,
    timeout: float = 300,
) -> dict[str, Any]:
    """Run the shared rubric locally or on a hosted endpoint after explicit clearance.

    This is an end-to-end plumbing/smoke path. The proposal's three named external judges
    must be run only after source terms are cleared and `external_api_allowed` is true.
    """
    if not 1 <= concurrency <= 64:
        raise ValueError("Judging concurrency must be between 1 and 64")
    if repeats < 1:
        raise ValueError("Judge repeats must be at least 1")
    if api_input_usd_per_million < 0 or api_output_usd_per_million < 0:
        raise ValueError("Judge API rates cannot be negative")
    validate_number(api_input_usd_per_million, "api_input_usd_per_million")
    validate_number(api_output_usd_per_million, "api_output_usd_per_million")
    validate_number(timeout, "timeout", minimum=0.001)
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("Judge endpoint must be an absolute HTTP(S) URL")
    if parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
        raise ValueError("Judge endpoint must not contain credentials, query, or fragment")
    local = parsed_url.hostname in {"127.0.0.1", "localhost", "::1"}
    if local:
        base_url = _validate_local_url(base_url)
    elif parsed_url.scheme != "https":
        raise ValueError("Hosted judge endpoints must use HTTPS")
    else:
        base_url = base_url.rstrip("/")
    input_rows = read_jsonl(inputs_path)
    metadata_records = read_jsonl(metadata_path)
    inputs = {row["example_id"]: row for row in input_rows}
    metadata_rows = {row["example_id"]: row for row in metadata_records}
    if len(inputs) != len(input_rows) or len(metadata_rows) != len(metadata_records):
        raise ValueError("Judge inputs and metadata must not contain duplicate example IDs")
    subset = read_json(judge_subset_path)
    subset_ids = subset.get("example_ids") if isinstance(subset, dict) else subset
    if not isinstance(subset_ids, list) or not subset_ids:
        raise ValueError("Frozen judge subset must be a non-empty JSON list of example IDs")
    if len(set(subset_ids)) != len(subset_ids):
        raise ValueError("Frozen judge subset contains duplicate IDs")
    missing = set(subset_ids) - inputs.keys() | (set(subset_ids) - metadata_rows.keys())
    if missing:
        raise ValueError(
            f"Judge subset IDs are missing from inputs or metadata: {sorted(missing)[:10]}"
        )
    for example_id in subset_ids:
        if not metadata_rows[example_id].get("study", {}).get("judge_subset", False):
            raise ValueError(f"Judge subset ID was not marked in frozen metadata: {example_id}")
    if local:
        api_key_env = "VLLM_API_KEY"
    else:
        if not allow_external:
            raise ValueError("Hosted judging requires explicit --allow-external")
        frozen_ids = {
            example_id
            for example_id, row in metadata_rows.items()
            if row.get("study", {}).get("judge_subset") is True
        }
        if len(subset_ids) != 50 or set(subset_ids) != frozen_ids:
            raise ValueError("Hosted judging requires the exact frozen 50-conversation subset")
        if cohort_config_path is None or not cohort_config_path.is_file():
            raise ValueError("Hosted judging requires the cohort configuration permission record")
        if read_json(cohort_config_path).get("external_api_allowed") is not True:
            raise ValueError("Hosted judging is disabled by the cohort configuration")
        if any(
            metadata_rows[example_id].get("study", {}).get("external_api_allowed") is not True
            for example_id in subset_ids
        ):
            raise ValueError("Hosted judging is disabled by one or more frozen metadata records")
        if not os.environ.get(api_key_env):
            raise ValueError(f"Set {api_key_env} before requesting hosted judging")
        if api_input_usd_per_million <= 0 and api_output_usd_per_million <= 0:
            raise ValueError("Supply current non-zero API token prices for hosted judging")

    subset_id_set = set(subset_ids)
    candidates = []
    seen_candidates = set()
    for path in generated_paths:
        for row in read_jsonl(path):
            if row.get("example_id") not in subset_id_set:
                continue
            if (
                row.get("status") != "success"
                or not isinstance(row.get("generated_note"), str)
                or not row["generated_note"].strip()
                or row.get("finish_reason") in {"length", "max_tokens", "content_filter"}
            ):
                raise ValueError(f"Failed/empty candidate note: {row.get('example_id')}")
            input_hash = stable_hash(inputs[row["example_id"]]["conversation"]["raw_text"])
            if row.get("input_sha256") and row["input_sha256"] != input_hash:
                raise ValueError("Candidate input hash differs from the judging conversation")
            condition = row.get("condition", row.get("method", "direct"))
            candidate_id = row.get("candidate_id") or f"{row.get('model', 'unknown')}::{condition}"
            key = (row["example_id"], candidate_id)
            if key in seen_candidates:
                raise ValueError(f"Duplicate generated candidate: {key}")
            seen_candidates.add(key)
            row["candidate_id"] = candidate_id
            row["_claim_key"] = f"{row['example_id']}::{candidate_id}"
            candidates.append(row)
    if not candidates:
        raise ValueError("No generated candidate notes were found in the frozen judge subset")
    active_ids = sorted({row["example_id"] for row in candidates})
    if not local:
        if set(active_ids) != subset_id_set:
            raise ValueError("Hosted judging requires all 50 frozen judge-subset conversations")
        ids_by_candidate: dict[str, set[str]] = {}
        for candidate in candidates:
            ids_by_candidate.setdefault(candidate["candidate_id"], set()).add(
                candidate["example_id"]
            )
        if any(candidate_ids != subset_id_set for candidate_ids in ids_by_candidate.values()):
            raise ValueError("Every hosted judge candidate must cover all 50 frozen conversations")
    evidence_path = evidence_path or output_path.with_suffix(output_path.suffix + ".evidence.json")
    if not local and not prepare_only and not evidence_path.is_file():
        raise ValueError(
            "Hosted judging requires pre-prepared shared evidence; prepare it once and reuse it "
            "for every judge model"
        )
    if evidence_path.exists():
        evidence = read_json(evidence_path)
        if evidence.get("input_sha256") != sha256_file(inputs_path):
            raise ValueError("Shared evidence was prepared from a different input file")
        if evidence.get("metadata_sha256") != sha256_file(metadata_path):
            raise ValueError("Shared evidence was prepared from different cohort metadata")
        if evidence.get("evidence_version") != EVIDENCE_VERSION:
            raise ValueError("Shared evidence version is stale; prepare evidence again")
        if evidence.get("extractor_prompt_sha256") != stable_hash(FACT_EXTRACTION_PROMPT):
            raise ValueError("Shared evidence fact-extraction prompt does not match this version")
        if evidence.get("claim_prompt_sha256") != stable_hash(CLAIM_EXTRACTION_PROMPT):
            raise ValueError("Shared evidence claim-extraction prompt does not match this version")
        if evidence.get("rubric_sha256") != stable_hash(SHARED_RUBRIC):
            raise ValueError("Shared evidence rubric does not match this version")
        if evidence.get("selected_ids_sha256") != stable_hash(active_ids):
            raise ValueError("Shared evidence selected conversation IDs do not match candidates")
        expected_hashes = {
            row["_claim_key"]: stable_hash(row["generated_note"]) for row in candidates
        }
        if evidence.get("candidate_note_sha256") != expected_hashes:
            raise ValueError("Shared evidence candidate note hashes do not match current notes")
        facts_by_id = evidence.get("facts_by_example_id")
        claims_by_candidate = evidence.get("claims_by_candidate_id")
        if not isinstance(facts_by_id, dict) or not isinstance(claims_by_candidate, dict):
            raise ValueError("Shared evidence is missing fact or claim lists")
        if facts_by_id.keys() != set(active_ids) or claims_by_candidate.keys() != set(
            expected_hashes
        ):
            raise ValueError(
                "Shared evidence does not contain all current conversation facts/claims"
            )
        if extractor_model and evidence.get("extractor_model") != extractor_model:
            raise ValueError("Shared evidence was prepared with a different extractor model")
        for example_id, facts_record in facts_by_id.items():
            if not isinstance(facts_record, dict) or not isinstance(
                facts_record.get("facts"), list
            ):
                raise ValueError(f"Shared evidence has an invalid fact list for {example_id}")
        for candidate_key, claims_record in claims_by_candidate.items():
            if not isinstance(claims_record, dict) or not isinstance(
                claims_record.get("claims"), list
            ):
                raise ValueError(f"Shared evidence has an invalid claim list for {candidate_key}")
        extractor_model = evidence.get("extractor_model")
    else:
        if local:
            extractor_model = extractor_model or model or _discover_model(base_url, timeout)
        else:
            extractor_model = extractor_model or model
            if not extractor_model:
                raise ValueError("Specify --extractor-model for a hosted evidence extractor")

        def extract_facts(example_id: str) -> tuple[str, dict[str, Any]]:
            return example_id, _extract_facts(
                inputs[example_id]["conversation"]["raw_text"],
                base_url=base_url,
                model=extractor_model,
                timeout=timeout,
                local=local,
                api_key_env=api_key_env,
            )

        def extract_candidate_claims(
            candidate: dict[str, Any],
        ) -> tuple[str, dict[str, Any]]:
            return candidate["_claim_key"], _extract_claims(
                candidate["generated_note"],
                base_url=base_url,
                model=extractor_model,
                timeout=timeout,
                local=local,
                api_key_env=api_key_env,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            facts_by_id = dict(executor.map(extract_facts, active_ids))
            claims_by_candidate = dict(executor.map(extract_candidate_claims, candidates))
        evidence = {
            "evidence_version": EVIDENCE_VERSION,
            "extractor_version": EXTRACTOR_VERSION,
            "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "extractor_prompt_sha256": stable_hash(FACT_EXTRACTION_PROMPT),
            "claim_prompt_sha256": stable_hash(CLAIM_EXTRACTION_PROMPT),
            "rubric_sha256": stable_hash(SHARED_RUBRIC),
            "extractor_model": extractor_model,
            "extractor_base_url": base_url,
            "extractor_is_local": local,
            "input_sha256": sha256_file(inputs_path),
            "metadata_sha256": sha256_file(metadata_path),
            "selected_ids_sha256": stable_hash(active_ids),
            "candidate_note_sha256": {
                row["_claim_key"]: stable_hash(row["generated_note"]) for row in candidates
            },
            "facts_by_example_id": facts_by_id,
            "claims_by_candidate_id": claims_by_candidate,
        }
        evidence["extractor_api_usage_total"] = _combine_usage(
            _sum_usage(facts_by_id), _sum_usage(claims_by_candidate)
        )
        evidence["extractor_api_cost_usd"] = round(
            _token_cost(
                evidence["extractor_api_usage_total"],
                api_input_usd_per_million if not local else 0.0,
                api_output_usd_per_million if not local else 0.0,
            ),
            9,
        )
        evidence["extractor_api_rates_usd_per_million"] = {
            "input": api_input_usd_per_million if not local else 0.0,
            "output": api_output_usd_per_million if not local else 0.0,
        }
        write_json(evidence_path, evidence)

    if prepare_only:
        return {
            "evidence_path": str(evidence_path.resolve()),
            "extractor_model": extractor_model,
            "candidate_count": len(candidates),
            "conversation_fact_lists": len(facts_by_id),
            "extractor_api_usage_total": evidence.get("extractor_api_usage_total", {}),
            "extractor_api_cost_usd": evidence.get("extractor_api_cost_usd", 0.0),
            "frozen_subset_size": len(subset_ids),
            "prepared_only": True,
        }

    if local:
        model = model or _discover_model(base_url, timeout)
    elif not model:
        raise ValueError("Specify --model for a hosted judge")

    def judge(candidate: dict[str, Any], repeat: int) -> dict[str, Any]:
        example_id = candidate["example_id"]
        claims = claims_by_candidate[candidate["_claim_key"]]["claims"]
        facts = facts_by_id[example_id]["facts"]
        user_payload = {
            "conversation": inputs[example_id]["conversation"]["raw_text"],
            "candidate_note": candidate["generated_note"],
            "conversation_facts": facts,
            "candidate_claims": claims,
        }
        response_text, judge_usage = _chat(
            base_url=base_url,
            model=model,
            system=SHARED_RUBRIC,
            user=json.dumps(user_payload, ensure_ascii=False),
            timeout=timeout,
            max_tokens=4096,
            local=local,
            api_key_env=api_key_env,
        )
        if not local and not any(judge_usage.values()):
            raise ValueError("Hosted judge response omitted token usage")
        labels = _json_object(response_text)
        validated = _validate_labels(labels, facts, claims)
        record = {
            "example_id": example_id,
            "dataset": metadata_rows[example_id].get("source", {}).get("dataset", "unknown"),
            "candidate_id": candidate["candidate_id"],
            "candidate_note_sha256": stable_hash(candidate["generated_note"]),
            "input_sha256": stable_hash(inputs[example_id]["conversation"]["raw_text"]),
            "model_under_test": candidate.get("model", "unknown"),
            "method": candidate.get("method", "direct"),
            "condition": candidate.get("condition", candidate.get("method", "direct")),
            "judge_model": model,
            "repeat": repeat,
            "extractor_model": extractor_model,
            "extractor_version": EXTRACTOR_VERSION,
            "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "judge_endpoint": base_url,
            "judge_is_local": local,
            "judge_api_rates_usd_per_million": {
                "input": api_input_usd_per_million if not local else 0.0,
                "output": api_output_usd_per_million if not local else 0.0,
            },
            "evidence_sha256": stable_hash(evidence),
            "judge_api_usage": judge_usage,
            "judge_api_cost_usd": round(
                _token_cost(
                    judge_usage,
                    api_input_usd_per_million if not local else 0.0,
                    api_output_usd_per_million if not local else 0.0,
                ),
                9,
            ),
            "claim_labels": validated["claim_labels"],
            "fact_labels": validated["fact_labels"],
        }
        validate_judge_record(record)
        return record

    jobs = [(candidate, repeat) for candidate in candidates for repeat in range(1, repeats + 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(lambda pair: judge(*pair), jobs))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, results)
    return {
        "output_path": str(output_path.resolve()),
        "evidence_path": str(evidence_path.resolve()),
        "judge_model": model,
        "judge_is_local": local,
        "extractor_model": extractor_model,
        "candidate_count": len(candidates),
        "judge_result_count": len(results),
        "judge_api_usage_total": _combine_usage(*(row["judge_api_usage"] for row in results)),
        "judge_api_cost_usd_total": round(sum(row["judge_api_cost_usd"] for row in results), 9),
        "extractor_api_usage_total": evidence.get("extractor_api_usage_total", {}),
        "extractor_api_cost_usd": evidence.get("extractor_api_cost_usd", 0.0),
        "conversation_fact_lists": len(facts_by_id),
        "frozen_subset_size": len(subset_ids),
        "input_file_sha256": sha256_file(inputs_path),
    }
