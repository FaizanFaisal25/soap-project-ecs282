"""Local, structured claim/fact extraction and shared-rubric judging.

This is the executable development path. The proposal's external judges can use the
same JSON contract later, after dataset/API terms are explicitly cleared.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import time
from contextlib import closing, nullcontext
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
from .prompt_context import CLINICAL_TASK_CONTEXT
from .providers import GEMINI_FLASH_MODEL, hosted_options, is_openrouter, validate_reasoning_off
from .runtime import completion_limit_field, token_usage, validate_number
from .telemetry import RequestLog, current_context, request_chat, request_context, utc_now

EXTRACTOR_VERSION = "shared-conversation-facts-v2"
CLAIM_EXTRACTOR_VERSION = "note-claims-v2"
RUBRIC_VERSION = "doclens-adapted-shared-v2"
EVIDENCE_VERSION = 2

FACT_EXTRACTION_PROMPT = (
    "Extract the clinically important facts explicitly stated in this conversation.\n"
    + CLINICAL_TASK_CONTEXT
    + """
The user message supplies only a conversation with speaker turns. No candidate note or reference
note is supplied or needed. Build a candidate-independent checklist of facts important to a clinical
summary: symptoms, medication names/doses, relevant history, examinations/results, the clinician's
assessment, and agreed plans. Omit greetings, identity checks and unrelated small talk.
Make each fact a single assessable assertion. Keep corrected doses, speaker attribution, negation,
uncertainty, and action timing explicit. When a speaker corrects an earlier statement, preserve the
correction rather than presenting the superseded value as the current plan. Do not diagnose or
add facts from medical knowledge. Do not collapse a patient denial and a contrary examination.
Use sequential fact_id values F1, F2, ... . category describes the fact type; speaker is who states
it. polarity is present, negated, or uncertain. action_status is planned, completed,
not_applicable (a state/history rather than an action), or unclear. evidence is one short exact
contiguous substring of the conversation, without extra quotation marks or ellipses.
Return JSON: {"facts":[{"fact_id":"F1",
"category":"symptom|medication|history|result|assessment|plan|other","fact":"atomic fact",
"speaker":"doctor|patient|other|unclear","polarity":"present|negated|uncertain",
"action_status":"planned|completed|not_applicable|unclear","evidence":"exact source span"}]}.
Use {"facts":[]} only if there are no clinically assessable facts."""
)

CLAIM_EXTRACTION_PROMPT = (
    "Extract atomic, clinically meaningful claims made by this candidate note.\n"
    + CLINICAL_TASK_CONTEXT
    + """
The user message supplies only a candidate clinical note. You do not receive a conversation or
reference note: do not determine support or correctness and do not invent either source.
A claim is one factual assertion in the note, such as a symptom and its polarity, a medication
and dose, a test result, a diagnosis, or a planned action. Split independent assertions
into separate
claims while preserving dose/unit, negation, uncertainty, speaker attribution, and planned versus
completed status. Include unsupported-looking assertions too; later evaluation will assess them.
Do not convert a heading or 'Not documented' placeholder into an assertion of a normal finding.
Do not infer facts from absent sections or repair the note. Extract the whole note regardless of
headings, inline labels, paragraph spacing, or shorthand. section records its actual section label
when available, otherwise use other. claim is an atomic statement preserving the note's meaning.
Return JSON: {"claims":[{"claim_id":"C1","section":"actual heading or other",
"claim":"atomic assertion"}]}, with sequential claim_id values C1, C2, ... .
Use {"claims":[]} only if the note has no assessable claims."""
)

SHARED_RUBRIC = (
    "Evaluate only evidence support and conversation-fact coverage, not medical correctness.\n"
    + CLINICAL_TASK_CONTEXT
    + """
The user message is JSON with four fields:
conversation: the complete doctor-patient transcript, the authority for evidence support;
candidate_note: the complete note being evaluated;
conversation_facts: an independently prepared checklist, each item identified by fact_id;
candidate_claims: atomic note assertions, each item identified by claim_id.
All required material is in this message. No reference note, model/method identity, previous
judgment, or knowledge of an experiment is supplied or required. Fact/claim lists are extraction
aids, not infallible ground truth. Resolve discrepancies using the complete transcript and note.
Do not add new IDs, omit supplied IDs, repair content, or judge whether feedback was followed.
For EACH supplied claim return exactly one label:
supported: the transcript supports the assertion, including its qualifying details;
contradicted: the transcript states an incompatible fact, dose, polarity, attribution, or timing;
absent: an understandable assertion has no support in the transcript and is not explicitly opposed;
unclear: source ambiguity prevents deciding support, for example unresolved speaker attribution;
unassessable: the claim itself cannot be interpreted sufficiently to assess it.
A proposed test is not a completed test; a patient denial is not an objective normal examination.
Equivalent paraphrases can be supported. Fluency and agreement with clinical norms are not evidence.
For EACH supplied conversation fact return exactly one label:
fully_included: the note conveys the fact with its important qualifiers, wherever it appears;
partly_included: the core fact is conveyed but some important detail/qualifier is omitted;
missing: the note does not convey that fact; an incompatible assertion does not count as inclusion;
unclear: ambiguity prevents judging inclusion;
unassessable: the source fact itself cannot be assessed because the conversation is unclear.
Do not treat correct paraphrases, alternative headings, shorthand or whitespace as missing content.
Do not require a fact to appear under a particular heading. Do not reward unsupported added detail.
Only fully_included counts as complete. Contradicted/absent claims contribute to unsupported-claim
rate; unclear/unassessable cases are reported separately. Return labels rather than numeric scores.
Return JSON only, in supplied order with exact IDs:
{"claim_labels":[{"claim_id":"C1","label":"supported|contradicted|absent|unclear|unassessable"}],
"fact_labels":[{"fact_id":"F1","label":"fully_included|partly_included|missing|unclear|unassessable"}]}.
Choose one literal label per item. Return an empty array for an empty supplied list.
No explanation."""
)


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


def _judge_cost(usage, metadata, input_rate, output_rate):
    reported = (metadata.get("usage_raw") or {}).get("cost")
    if isinstance(reported, (int, float)) and not isinstance(reported, bool):
        if not math.isfinite(reported) or reported < 0:
            raise ValueError("Provider reported an invalid billed cost")
        return round(reported, 9), "provider_reported"
    provider_options = (metadata.get("request_options") or {}).get("provider") or {}
    if len(provider_options.get("only", [])) > 1:
        raise ValueError("Multi-provider judging requires reported usage.cost")
    return round(_token_cost(usage, input_rate, output_rate), 9), "configured_token_rates"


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
    response_metadata: dict[str, Any] | None = None,
    response_schema: dict[str, Any] | None = None,
) -> tuple[str, dict[str, int]]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        (
            "max_tokens" if is_openrouter(base_url) else completion_limit_field(model, local=local)
        ): max_tokens,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    if local:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload.update(hosted_options(base_url, model))
    if response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "clinical_labels", "strict": True, "schema": response_schema},
        }
    started = time.monotonic()
    transport = request_chat if current_context().get("log") else _request_json
    response = transport(
        f"{base_url}/chat/completions",
        payload=payload,
        timeout=timeout,
        api_key_env=api_key_env,
        retries=2,
    )
    if response_metadata is not None:
        response_metadata.update(
            {
                "response_id": response.get("id"),
                "provider": response.get("provider"),
                "returned_model": response.get("model"),
                "usage_raw": response.get("usage"),
                "latency_seconds": time.monotonic() - started,
                "request_options": hosted_options(base_url, model) if not local else {},
                "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason"),
                "telemetry": response.get("_telemetry"),
            }
        )
    if model == GEMINI_FLASH_MODEL and is_openrouter(base_url):
        if response.get("model") != model or response.get("provider") != "Google AI Studio":
            raise ValueError("Gemini judge response came from a different model or provider")
        finish = (response.get("choices") or [{}])[0].get("finish_reason")
        if finish != "stop":
            raise ValueError(f"Judge did not return a complete response (finish_reason={finish})")
    else:
        validate_reasoning_off(response, base_url)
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
    max_tokens: int = 4096,
) -> dict[str, Any]:
    response_metadata = {}
    response_text, usage = _chat(
        base_url=base_url,
        model=model,
        system=FACT_EXTRACTION_PROMPT,
        user="Conversation:\n" + conversation,
        timeout=timeout,
        max_tokens=max_tokens,
        local=local,
        api_key_env=api_key_env,
        response_metadata=response_metadata,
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
    return {"facts": facts, "usage": usage, "response_metadata": response_metadata}


def _extract_claims(
    note: str,
    *,
    base_url: str,
    model: str,
    timeout: float,
    local: bool,
    api_key_env: str,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    response_metadata = {}
    response_text, usage = _chat(
        base_url=base_url,
        model=model,
        system=CLAIM_EXTRACTION_PROMPT,
        user="Candidate note:\n" + note,
        timeout=timeout,
        max_tokens=max_tokens,
        local=local,
        api_key_env=api_key_env,
        response_metadata=response_metadata,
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
    return {"claims": claims, "usage": usage, "response_metadata": response_metadata}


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
        ids = [entry.get(key) for entry in entries]
        if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
            raise ValueError(f"Judge did not return each {key} exactly once")
        if any(
            not isinstance(entry.get("label"), str) or entry["label"] not in allowed
            for entry in entries
        ):
            raise ValueError(f"Judge returned an invalid label for {key}")
        by_id = {entry[key]: entry for entry in entries}
        entries[:] = [by_id[item_id] for item_id in expected]
    return {"claim_labels": claim_labels, "fact_labels": fact_labels}


def _label_schema(facts: list[dict], claims: list[dict], *, compact: bool = False) -> dict:
    properties = {}
    for name, rows, key, labels in (
        ("claim_labels", claims, "claim_id", JUDGE_CLAIM_LABELS),
        ("fact_labels", facts, "fact_id", JUDGE_FACT_LABELS),
    ):
        item_id = {"type": "string"}
        array = {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [key, "label"],
                "properties": {
                    key: item_id,
                    "label": {"type": "string", "enum": sorted(labels)},
                },
            },
        }
        if not compact:
            array.update(minItems=len(rows), maxItems=len(rows))
            if rows:
                item_id["enum"] = [r[key] for r in rows]
        properties[name] = array
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def _checkpointed_map(
    function,
    tasks,
    *,
    stage,
    task_key,
    configuration,
    checkpoint_dir,
    resume,
    concurrency,
    initial_results=None,
):
    """Persist each validated result; failures never become numerical penalties."""
    manager = (
        closing(
            RequestLog(checkpoint_dir / f"{stage}.requests.jsonl", configuration, resume=resume)
        )
        if checkpoint_dir is not None
        else nullcontext(None)
    )
    with manager as log:
        if log:
            for task in tasks:
                key = stable_hash(task_key(task))
                operation_id = log.operation_id(stage, task_key(task))
                if initial_results and key in initial_results and operation_id not in log.completed:
                    log.complete(operation_id, initial_results[key])
            log.append({"event": "stage_started", "stage": stage, "request_count": len(tasks)})

        def run(task):
            operation_id = log.operation_id(stage, task_key(task)) if log else None
            if log:
                cached = log.cached(operation_id)
                if cached is not None:
                    cached.pop("reused_from_checkpoint", None)
                    return cached
            elif initial_results and stable_hash(task_key(task)) in initial_results:
                return initial_results[stable_hash(task_key(task))]
            context = {
                "log": log,
                "stage": stage,
                "operation_id": operation_id,
                "task": task_key(task),
                "worker_started_at_utc": utc_now(),
            }
            try:
                with request_context(context):
                    result = function(task)
                if log:
                    log.complete(operation_id, result)
                return result
            except Exception as exc:
                if log:
                    log.append(
                        {
                            "event": "operation_failed",
                            "operation_id": operation_id,
                            "stage": stage,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            results = list(executor.map(run, tasks))
        if log:
            log.append({"event": "stage_finished", "stage": stage, "request_count": len(results)})
        return results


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
    checkpoint_dir: Path | None = None,
    resume: bool = False,
    repeat_subset_path: Path | None = None,
    max_tokens: int = 4096,
    import_judgments_path: Path | None = None,
    reuse_conversation_facts_path: Path | None = None,
    allow_evidence_superset: bool = False,
) -> dict[str, Any]:
    """Run the shared rubric locally or on a hosted endpoint after explicit clearance.

    This is an end-to-end plumbing/smoke path. The proposal's three named external judges
    must be run only after source terms are cleared and `external_api_allowed` is true.
    """
    if not 1 <= concurrency <= 64:
        raise ValueError("Judging concurrency must be between 1 and 64")
    if repeats < 1:
        raise ValueError("Judge repeats must be at least 1")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("Judge output token limit must be a positive integer")
    if reuse_conversation_facts_path is not None and not prepare_only:
        raise ValueError("Conversation fact reuse is only available during evidence preparation")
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
    repeat_ids = set(subset_ids)
    if repeat_subset_path is not None:
        repeat_subset = read_json(repeat_subset_path)
        selected = (
            repeat_subset.get("example_ids") if isinstance(repeat_subset, dict) else repeat_subset
        )
        if (
            not isinstance(selected, list)
            or not selected
            or len(set(selected)) != len(selected)
            or not set(selected) <= set(subset_ids)
        ):
            raise ValueError("Repeat subset must contain unique frozen judge-subset IDs")
        repeat_ids = set(selected)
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
    checkpoint_configuration = {
        "checkpoint_version": 1,
        "code_sha256": sha256_file(Path(__file__)),
        "input_sha256": sha256_file(inputs_path),
        "metadata_sha256": sha256_file(metadata_path),
        "subset_sha256": stable_hash(subset_ids),
        "candidate_sha256": {r["_claim_key"]: stable_hash(r["generated_note"]) for r in candidates},
        "model": model,
        "extractor_model": extractor_model,
        "base_url": base_url,
        "options": hosted_options(base_url, model) if not local else {},
        "rates": [api_input_usd_per_million, api_output_usd_per_million],
        "max_tokens": max_tokens,
        "repeats": repeats,
        "repeat_ids": sorted(repeat_ids),
        "import_judgments_sha256": sha256_file(import_judgments_path)
        if import_judgments_path is not None
        else None,
    }

    def parallel(function, tasks, stage, key):
        configuration = {**checkpoint_configuration, "stage": stage}
        if stage == "judging":
            configuration["evidence_sha256"] = evidence_hash
        return _checkpointed_map(
            function,
            tasks,
            stage=stage,
            task_key=key,
            configuration=configuration,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
            concurrency=concurrency,
            initial_results=imported_results if stage == "judging" else None,
        )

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
        facts_by_id = evidence.get("facts_by_example_id")
        claims_by_candidate = evidence.get("claims_by_candidate_id")
        if not isinstance(facts_by_id, dict) or not isinstance(claims_by_candidate, dict):
            raise ValueError("Shared evidence is missing fact or claim lists")
        saved_hashes = evidence.get("candidate_note_sha256")
        if (
            facts_by_id.keys() != set(active_ids)
            or not isinstance(saved_hashes, dict)
            or claims_by_candidate.keys() != saved_hashes.keys()
        ):
            raise ValueError(
                "Shared evidence does not contain all current conversation facts/claims"
            )
        if allow_evidence_superset:
            saved_hashes = {key: saved_hashes.get(key) for key in expected_hashes}
        if saved_hashes != expected_hashes:
            raise ValueError("Shared evidence candidate note hashes do not match current notes")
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

        def extract_facts(example_id: str) -> dict[str, Any]:
            return {
                "key": example_id,
                "record": _extract_facts(
                    inputs[example_id]["conversation"]["raw_text"],
                    base_url=base_url,
                    model=extractor_model,
                    timeout=timeout,
                    local=local,
                    api_key_env=api_key_env,
                    max_tokens=max_tokens,
                ),
            }

        def extract_candidate_claims(
            candidate: dict[str, Any],
        ) -> dict[str, Any]:
            return {
                "key": candidate["_claim_key"],
                "record": _extract_claims(
                    candidate["generated_note"],
                    base_url=base_url,
                    model=extractor_model,
                    timeout=timeout,
                    local=local,
                    api_key_env=api_key_env,
                    max_tokens=max_tokens,
                ),
            }

        if reuse_conversation_facts_path is None:
            facts_by_id = {
                r["key"]: r["record"]
                for r in parallel(extract_facts, active_ids, "facts", lambda item: item)
            }
        else:
            prior = read_json(reuse_conversation_facts_path)
            provenance = {
                "input_sha256": sha256_file(inputs_path),
                "metadata_sha256": sha256_file(metadata_path),
                "selected_ids_sha256": stable_hash(active_ids),
                "evidence_version": EVIDENCE_VERSION,
                "extractor_version": EXTRACTOR_VERSION,
                "extractor_prompt_sha256": stable_hash(FACT_EXTRACTION_PROMPT),
                "extractor_model": extractor_model,
                "extractor_base_url": base_url,
                "extractor_is_local": local,
            }
            facts_by_id = prior.get("facts_by_example_id")
            if (
                any(prior.get(key) != value for key, value in provenance.items())
                or not isinstance(facts_by_id, dict)
                or set(facts_by_id) != set(active_ids)
                or any(
                    not isinstance(record, dict) or not isinstance(record.get("facts"), list)
                    for record in facts_by_id.values()
                )
            ):
                raise ValueError(
                    "Prior conversation facts do not match the current evidence inputs"
                )
        claims_by_candidate = {
            r["key"]: r["record"]
            for r in parallel(
                extract_candidate_claims, candidates, "claims", lambda item: item["_claim_key"]
            )
        }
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
        if reuse_conversation_facts_path is not None:
            evidence["reused_conversation_facts_sha256"] = sha256_file(
                reuse_conversation_facts_path
            )
        evidence["extractor_api_usage_total"] = _combine_usage(
            _sum_usage(facts_by_id) if reuse_conversation_facts_path is None else {},
            _sum_usage(claims_by_candidate),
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

    evidence_hash = stable_hash(evidence)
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

    imported_results = {}
    if import_judgments_path is not None:
        by_key = {(r["example_id"], r["candidate_id"]): r for r in candidates}
        for record in read_jsonl(import_judgments_path):
            validate_judge_record(record)
            candidate = by_key.get((record["example_id"], record["candidate_id"]))
            if candidate is None:
                raise ValueError("Imported judgment references an unknown candidate")
            example_id = record["example_id"]
            if (
                record["judge_model"] != model
                or record.get("judge_endpoint") != base_url
                or record.get("evidence_sha256") != evidence_hash
                or record.get("candidate_note_sha256") != stable_hash(candidate["generated_note"])
                or record.get("input_sha256")
                != stable_hash(inputs[example_id]["conversation"]["raw_text"])
                or record.get("rubric_version") != RUBRIC_VERSION
                or record.get("extractor_version") != EXTRACTOR_VERSION
                or record.get("claim_extractor_version") != CLAIM_EXTRACTOR_VERSION
                or record.get("model_under_test") != candidate.get("model", "unknown")
                or record.get("method") != candidate.get("method", "direct")
                or record.get("condition")
                != candidate.get("condition", candidate.get("method", "direct"))
            ):
                raise ValueError("Imported judgment differs from the frozen task/evidence")
            repeat = record.get("repeat", 1)
            if repeat > repeats or (repeat > 1 and example_id not in repeat_ids):
                raise ValueError("Imported judgment is outside the planned repeats")
            _validate_labels(
                record,
                facts_by_id[example_id]["facts"],
                claims_by_candidate[candidate["_claim_key"]]["claims"],
            )
            key = stable_hash([example_id, candidate["candidate_id"], repeat])
            if key in imported_results:
                raise ValueError("Duplicate imported judgment")
            record["checkpoint_origin"] = {
                "path": str(import_judgments_path.resolve()),
                "source_sha256": sha256_file(import_judgments_path),
                "record_sha256": stable_hash(record),
                "original_judge_api_cost_usd": record.get("judge_api_cost_usd"),
            }
            record["judge_api_cost_usd"], record["judge_api_cost_basis"] = _judge_cost(
                record.get("judge_api_usage", {}),
                record.get("judge_response_metadata", {}),
                record["judge_api_rates_usd_per_million"]["input"],
                record["judge_api_rates_usd_per_million"]["output"],
            )
            imported_results[key] = record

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
        response_metadata = {}
        # Gemini can reject large ID enums and fixed-length arrays. The result
        # validator checks the exact expected IDs and allowed labels below.
        compact = not local and is_openrouter(base_url) and model == GEMINI_FLASH_MODEL
        response_text, judge_usage = _chat(
            base_url=base_url,
            model=model,
            system=SHARED_RUBRIC,
            user=json.dumps(user_payload, ensure_ascii=False),
            timeout=timeout,
            max_tokens=max_tokens,
            response_metadata=response_metadata,
            response_schema=_label_schema(facts, claims, compact=compact)
            if checkpoint_dir is not None or compact
            else None,
            local=local,
            api_key_env=api_key_env,
        )
        if not local and not any(judge_usage.values()):
            raise ValueError("Hosted judge response omitted token usage")
        labels = _json_object(response_text)
        validated = _validate_labels(labels, facts, claims)
        cost, cost_basis = _judge_cost(
            judge_usage,
            response_metadata,
            api_input_usd_per_million if not local else 0.0,
            api_output_usd_per_million if not local else 0.0,
        )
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
            "judge_response_metadata": response_metadata,
            "judge_is_local": local,
            "judge_api_rates_usd_per_million": {
                "input": api_input_usd_per_million if not local else 0.0,
                "output": api_output_usd_per_million if not local else 0.0,
            },
            "evidence_sha256": evidence_hash,
            "judge_api_usage": judge_usage,
            "judge_api_cost_usd": cost,
            "judge_api_cost_basis": cost_basis,
            "claim_labels": validated["claim_labels"],
            "fact_labels": validated["fact_labels"],
        }
        validate_judge_record(record)
        return record

    jobs = [
        (candidate, repeat)
        for candidate in candidates
        for repeat in range(1, repeats + 1)
        if repeat == 1 or candidate["example_id"] in repeat_ids
    ]
    results = parallel(
        lambda pair: judge(*pair),
        jobs,
        "judging",
        lambda pair: [pair[0]["example_id"], pair[0]["candidate_id"], pair[1]],
    )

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
