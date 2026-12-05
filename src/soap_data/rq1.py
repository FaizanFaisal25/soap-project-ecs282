"""End-to-end RQ1 execution with fixed note-count inference budgets.

RQ1 compares direct generation, one feedback/refinement round, and best-of-N selection
at fixed N=2/4/8 note budgets. Every condition reuses the same first draft.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import threading
import time
import urllib.parse
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .generation import (
    DEFAULT_BASE_URL,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    MAX_CONCURRENCY,
    PROMPT_TEMPLATES,
    PROMPT_VERSION,
    _discover_model,
    _message_text,
    _select_prompt,
    _validate_local_url,
)
from .io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from .prompt_context import CLINICAL_TASK_CONTEXT
from .providers import hosted_options, is_openrouter, validate_reasoning_off
from .refinement import (
    REVISION_INSTRUCTIONS,
    feedback_messages,
    feedback_schema,
    revision_messages,
    validate_feedback_references,
)
from .runtime import completion_limit_field, token_usage, validate_number
from .telemetry import (
    ChatRequestError,
    RequestLog,
    current_context,
    request_chat,
    request_context,
    server_metrics_snapshot,
    tokenizer_guard,
    utc_now,
)

RQ1_METHODS = {"direct", "refinement", "best_of_n"}
RQ1_RUNNER_VERSION = 5
RQ1_NOTE_BUDGETS = (2, 4, 8)
RQ1_BUDGET_BASIS = "generated_note_count"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_proposal_auxiliary_model(model: str) -> bool:
    normalized = "".join(character for character in model.casefold() if character.isalnum())
    return "gpt6luna" in normalized


FEEDBACK_PROMPT = (
    "Review a draft clinical SOAP note against the doctor-patient conversation.\n"
    + CLINICAL_TASK_CONTEXT
    + """
Your task is to return actionable corrections, not to rewrite or score the note.
The user message is JSON with source_spans. Each entry has text, source, and source_turn.
C IDs are ordered contiguous conversation spans; D IDs are ordered contiguous draft-note spans.
Several spans can belong to the same turn. Read them together in their supplied order.
The conversation is the factual source. The draft is the proposed summary and may be wrong.
Review the entire draft for unsupported/contradicted claims, then scan conversation facts for
important omissions. Organize corrections as S, O, A, P, or other, using the definitions above.
Use action add for a missing fact; correct for an incorrect fact; clarify for lost attribution,
uncertainty or timing; remove for an unsupported claim. Do not prescribe independent treatment.
For add/correct/clarify, cite ONE supplied C ID supporting the correction. For removal of an
unsupported draft claim, cite its D ID and explain the unsupported assertion. A draft reference
locates a claim to remove; it does not prove it true. No reference note is supplied or needed.
Write each issue as a concrete edit, including the required source-supported replacement/detail.
Preserve ambiguity actually present in the source. Avoid stylistic and speculative corrections.
Copy only evidence IDs, not quotations: code will retrieve the original span and turn label.
Never invent IDs or combine several IDs into a single evidence_id. Use sequential issue IDs.
Return JSON with exactly this shape, using one actual section and action value per item:
{"feedback":[{"issue_id":"I1","section":"S|O|A|P|other","issue":"actionable edit",
"evidence_id":"C1","action":"add|remove|correct|clarify"}]}.
Use {"feedback":[]} if no evidence-supported correction is warranted."""
)

RERANK_PROMPT = (
    "Select the best draft for faithful and complete clinical documentation.\n"
    + CLINICAL_TASK_CONTEXT
    + """
You receive three labelled parts: note-format instructions, the complete conversation, and a JSON
array of candidate notes. Each candidate has candidate_id and note. The IDs are arbitrary labels,
not quality rankings. All candidates summarize the same conversation; no prior selections or
reference note are supplied or needed. Assess each candidate independently against
that conversation.
Prioritize supported claims and preservation of medication details, negation, attribution,
uncertainty, and planned/completed actions. Penalize contradictions, unsupported additions, and
omissions of important symptoms, medications, results, assessments, and agreed plans.
Among similarly
faithful and complete candidates, prefer the requested note format and concise organization.
Longer text, fluent language, and agreement with other candidates do not establish factual support.
The format instructions may contain a fictional example; it is a style guide only, never evidence
about this patient. Do not rewrite notes, combine candidates, or return ratings or explanations.
Select exactly one supplied candidate_id, even if all candidates have flaws. If they are equally
good, select the earliest candidate in the supplied array as a deterministic tie-break.
Return only JSON: {"selected_candidate_id":"candidate-0"}, replacing candidate-0 with the exact
selected ID. Candidate order, model identity, and knowledge of an experiment confer no advantage."""
)


def _is_local_url(base_url: str) -> bool:
    return urllib.parse.urlsplit(base_url).hostname in LOCAL_HOSTS


def _validate_aux_endpoint(
    *,
    base_url: str,
    api_key_env: str,
    allow_external: bool,
    config_external_allowed: bool,
    metadata_rows: list[dict[str, Any]],
) -> tuple[str, bool]:
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Auxiliary model URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Auxiliary model URL must not contain credentials, query, or fragment")
    local = parsed.hostname in LOCAL_HOSTS
    if local:
        return base_url.rstrip("/"), True
    if parsed.scheme != "https":
        raise ValueError("Hosted auxiliary endpoints must use HTTPS")
    if not allow_external:
        raise ValueError("Hosted auxiliary calls require explicit --allow-external")
    if not config_external_allowed or any(
        row.get("study", {}).get("external_api_allowed") is not True for row in metadata_rows
    ):
        raise ValueError("External processing is disabled in cohort config or metadata")
    if not os.environ.get(api_key_env):
        raise ValueError(f"Set {api_key_env} for the hosted auxiliary model")
    return base_url.rstrip("/"), False


def _parse_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("Structured model response contains no JSON object")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("Structured model response must be a JSON object")
    return value


def _usage(response: dict[str, Any]) -> dict[str, int]:
    return token_usage(response.get("usage"))


def _call_chat(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    timeout: float,
    api_key_env: str,
    local: bool,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
    length_retries: int = 0,
) -> dict[str, Any]:
    context = current_context()
    log = context.get("log")
    if local and log:
        max_tokens = log.output_token_limit_overrides.get(context.get("operation_id"), max_tokens)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        (
            "max_tokens" if is_openrouter(base_url) else completion_limit_field(model, local=local)
        ): max_tokens,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    if local:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload.update(hosted_options(base_url, model))
    if response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "soap_feedback_v2", "strict": True, "schema": response_schema},
        }
    elif json_mode:
        payload["response_format"] = {"type": "json_object"}
    if local:
        payload.update(
            {
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
            }
        )
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    initial_seed = seed
    started = time.monotonic()
    cap_attempts = []
    for attempt in range(length_retries + 1):
        try:
            response = request_chat(
                f"{base_url}/chat/completions",
                payload=payload,
                timeout=timeout,
                retries=2,
                api_key_env=api_key_env,
                context={
                    **context,
                    "local": local,
                    **({"generation_seed_attempt": attempt + 1} if length_retries else {}),
                },
            )
            break
        except ChatRequestError as exc:
            if (
                not local
                or initial_seed is None
                or attempt == length_retries
                or exc.error != "Incomplete completion: finish_reason=length"
            ):
                raise
            cap_attempts.extend(exc.attempts)
            seed = _stable_seed(initial_seed, "decoding-output-cap", str(attempt + 1))
            payload["seed"] = seed
    validate_reasoning_off(response, base_url)
    text, finish_reason, usage = _message_text(response)
    telemetry = response["_telemetry"]
    latency = telemetry["request_wall_seconds"]
    if attempt:
        latency = time.monotonic() - started
        telemetry = {
            **telemetry,
            "output_cap_retries": attempt,
            "total_generation_seconds_including_output_cap_retries": latency,
            "initial_seed": initial_seed,
            "output_cap_retry_attempts": cap_attempts,
        }
    return {
        "text": text,
        "finish_reason": finish_reason,
        "usage": _usage(response),
        **(
            {
                "resource_token_usage": _add_usage(
                    _usage(response), *(token_usage(r.get("usage_raw")) for r in cap_attempts)
                )
            }
            if cap_attempts
            else {}
        ),
        "latency_seconds": latency,
        "response_id": response.get("id"),
        "returned_model": response.get("model"),
        "system_fingerprint": response.get("system_fingerprint"),
        "telemetry": telemetry,
        "request_parameters": {key: value for key, value in payload.items() if key != "messages"},
        "prompt_sha256": stable_hash(messages),
        "seed": seed,
    }


def _stable_seed(base_seed: int, example_id: str, operation: str) -> int:
    return (int(stable_hash([base_seed, example_id, operation])[:8], 16) % 2_147_483_647) or 1


class _GpuSampler:
    """Sample device-wide resource use; request allocation remains an estimate."""

    def __init__(self, gpu_index: int | None, interval: float = 1.0, sample_sink: Any = None):
        self.gpu_index = gpu_index
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.sample_sink = sample_sink

    def _sample(self) -> None:
        if self.gpu_index is None:
            return
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--id",
                    str(self.gpu_index),
                    "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            values = [value.strip() for value in result.stdout.splitlines()[0].split(",")]
            numbers = []
            for value in values:
                try:
                    numbers.append(float(value))
                except ValueError:
                    numbers.append(None)
            if len(numbers) != 5 or numbers[0] is None or numbers[1] is None:
                return
            self.samples.append(
                {
                    "at_utc": utc_now(),
                    "monotonic_seconds": time.monotonic(),
                    "utilization_percent": numbers[0],
                    "memory_used_mib": numbers[1],
                    "power_watts": numbers[2],
                    "temperature_c": numbers[3],
                    "sm_clock_mhz": numbers[4],
                }
            )
            if self.sample_sink:
                self.sample_sink(self.samples[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return

    def start(self) -> None:
        self._sample()
        if self.gpu_index is None:
            return

        def poll() -> None:
            while not self.stop_event.wait(self.interval):
                self._sample()

        self.thread = threading.Thread(target=poll, daemon=True, name="soap-rq1-gpu-sampler")
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join(timeout=3)
            self._sample()
        result = {
            "gpu_index": self.gpu_index,
            "sampling_interval_seconds": self.interval,
            "sample_count": len(self.samples),
            "samples": self.samples,
            "peak_memory_mib": max((s["memory_used_mib"] for s in self.samples), default=None),
            "gpu_active_seconds": None,
            "gpu_wall_seconds": None,
            "energy_joules_estimate": None,
            "measurement_scope": "whole device, including resident vLLM model and other work",
        }
        if len(self.samples) < 2:
            result["status"] = "unavailable" if not self.samples else "insufficient_samples"
            return result
        active = 0.0
        energy = 0.0
        energy_complete = True
        for first, second in zip(self.samples, self.samples[1:]):
            elapsed = second["monotonic_seconds"] - first["monotonic_seconds"]
            active += elapsed * (first["utilization_percent"] + second["utilization_percent"]) / 200
            if first["power_watts"] is None or second["power_watts"] is None:
                energy_complete = False
            else:
                energy += elapsed * (first["power_watts"] + second["power_watts"]) / 2
        result.update(
            {
                "gpu_active_seconds": active,
                "gpu_wall_seconds": self.samples[-1]["monotonic_seconds"]
                - self.samples[0]["monotonic_seconds"],
                "energy_joules_estimate": energy if energy_complete else None,
                "status": "measured_utilization_integral",
            }
        )
        return result


def _measure_stage(
    name: str,
    tasks: list[Any],
    function: Callable[[Any], dict[str, Any]],
    *,
    concurrency: int,
    gpu_index: int | None,
    request_log: RequestLog | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Measure each worker independently; keep queue time separate from HTTP time."""
    all_cached = request_log is not None and all(
        request_log.operation_id(name, task) in request_log.completed for task in tasks
    )
    stage_id = uuid.uuid4().hex
    sampler = _GpuSampler(
        None if all_cached else gpu_index,
        sample_sink=(
            lambda sample: request_log.append(
                {
                    "event": "gpu_sample",
                    "stage": name,
                    "stage_id": stage_id,
                    "gpu_index": gpu_index,
                    **sample,
                }
            )
        )
        if request_log
        else None,
    )
    if request_log and gpu_index is not None and not all_cached:
        server_metrics_snapshot(request_log, name, "before")
    sampler.start()
    started = time.monotonic()
    if request_log:
        request_log.append(
            {
                "event": "stage_started",
                "stage": name,
                "stage_id": stage_id,
                "task_count": len(tasks),
                "concurrency_limit": concurrency,
            }
        )
    active = 0
    max_active = 0
    lock = threading.Lock()
    completed: dict[int, dict[str, Any]] = {}
    errors: list[Exception] = []
    cancelled = 0

    def run_task(index: int, task: Any, queued: float, queued_utc: str) -> dict[str, Any]:
        nonlocal active, max_active
        worker_started = time.monotonic()
        operation_id = (
            request_log.operation_id(name, task) if request_log else stable_hash([name, task])
        )
        if request_log:
            cached = request_log.cached(operation_id)
            if cached is not None:
                return cached
        with lock:
            active += 1
            max_active = max(max_active, active)
        context = {
            "log": request_log,
            "operation_id": operation_id,
            "stage": name,
            "stage_id": stage_id,
            "example_id": task[0] if isinstance(task, tuple) else task,
            "dataset": str(task[0] if isinstance(task, tuple) else task).split(":", 1)[0],
            "prompt_version": PROMPT_VERSION,
            "candidate_index": task[1] if isinstance(task, tuple) and len(task) > 1 else None,
            "queued_at_utc": queued_utc,
            "worker_started_at_utc": utc_now(),
            "client_queue_seconds": worker_started - queued,
        }
        try:
            with request_context(context):
                result = function(task)
            result["execution_timing"] = {
                key: value for key, value in context.items() if key not in {"log"}
            }
            result["execution_timing"]["worker_seconds"] = time.monotonic() - worker_started
            result["execution_timing"]["completed_at_utc"] = utc_now()
            result["stage_elapsed_seconds"] = time.monotonic() - started
            result["reused_from_checkpoint"] = False
            # Preserve a successful request even if a later request or process fails.
            if request_log:
                request_log.complete(operation_id, result)
            return result
        except Exception as exc:
            if request_log:
                request_log.append(
                    {
                        "event": "operation_failed",
                        "operation_id": operation_id,
                        "stage": name,
                        "stage_id": stage_id,
                        "task_index": index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            raise
        finally:
            with lock:
                active -= 1

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {}
            for index, task in enumerate(tasks):
                queued = time.monotonic()
                futures[executor.submit(run_task, index, task, queued, utc_now())] = index
            for future in concurrent.futures.as_completed(futures):
                try:
                    completed[futures[future]] = future.result()
                except concurrent.futures.CancelledError:
                    cancelled += 1
                except Exception as exc:
                    errors.append(exc)
                    for pending in futures:
                        pending.cancel()
    finally:
        gpu = sampler.stop()
        if request_log and gpu_index is not None and not all_cached:
            server_metrics_snapshot(request_log, name, "after")
    results = [completed[index] for index in sorted(completed)]
    new_results = [r for r in results if not r.get("reused_from_checkpoint")]
    gpu_seconds = gpu["gpu_active_seconds"]
    weights = [max(1, sum(r.get("resource_token_usage", r["usage"]).values())) for r in new_results]
    total_weight = sum(weights)
    for result, weight in zip(new_results, weights, strict=True):
        result["gpu_seconds_allocated"] = (
            gpu_seconds * weight / total_weight if gpu_seconds is not None and not errors else None
        )
        if request_log:
            request_log.complete(result["execution_timing"]["operation_id"], result)
    for result in results:
        result.setdefault("gpu_seconds_allocated", None)
    elapsed = time.monotonic() - started
    stage = {
        "stage": name,
        "stage_id": stage_id,
        "request_count": len(results),
        "new_request_count": len(new_results),
        "reused_request_count": len(results) - len(new_results),
        "failed_request_count": len(errors),
        "cancelled_before_start_count": cancelled,
        "concurrency_limit": concurrency,
        "max_in_flight": max_active,
        "elapsed_seconds": elapsed,
        "new_requests_per_second": len(new_results) / elapsed if elapsed else None,
        "gpu": gpu,
        "allocated_gpu_seconds_total": sum(r["gpu_seconds_allocated"] or 0 for r in results)
        if results and all(r["gpu_seconds_allocated"] is not None for r in results)
        else None,
        "input_tokens": sum(r["usage"]["input_tokens"] for r in results),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in results),
        "new_input_tokens": sum(r["usage"]["input_tokens"] for r in new_results),
        "new_output_tokens": sum(r["usage"]["output_tokens"] for r in new_results),
        "latency_seconds_median": statistics.median(r["latency_seconds"] for r in results)
        if results
        else None,
        "latency_seconds_p95": sorted(r["latency_seconds"] for r in results)[
            int(0.95 * (len(results) - 1))
        ]
        if results
        else None,
    }
    if request_log:
        request_log.append({"event": "stage_finished", **stage})
    if errors:
        raise errors[0]
    return results, stage


def _add_usage(*usages: dict[str, int]) -> dict[str, int]:
    return {
        key: sum(usage.get(key, 0) for usage in usages) for key in ("input_tokens", "output_tokens")
    }


def _sum_gpu_seconds(*values: float | None) -> float | None:
    return (
        round(sum(value for value in values if value is not None), 6)
        if all(value is not None for value in values)
        else None
    )


def _feedback_items(
    data: dict[str, Any],
    conversation: str | None = None,
    *,
    require_exact_evidence: bool = False,
    draft: str | None = None,
) -> list[dict[str, Any]]:
    if draft is not None:
        if conversation is None:
            raise ValueError("Indexed feedback requires the conversation")
        return validate_feedback_references(data, conversation, draft)
    items = data.get("feedback")
    if isinstance(items, dict):
        items = [items]
    if items is None and data.get("issue"):
        items = [data]
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("Feedback response must include a feedback array")
    for item in items:
        if not all(
            isinstance(item.get(key), str) and item[key].strip()
            for key in (
                "issue",
                "section",
                "evidence",
                "action",
            )
        ):
            raise ValueError("Every feedback item needs issue, section, evidence, and action text")
        if item["section"] not in {"S", "O", "A", "P", "other"}:
            raise ValueError("Feedback item has an invalid SOAP section")
        if item["action"] not in {"add", "remove", "correct", "clarify"}:
            raise ValueError("Feedback item has an invalid action")
        if item.get("source_turn") is not None and not isinstance(item.get("source_turn"), str):
            raise ValueError("Feedback source_turn must be text when provided")
        if conversation is not None:
            item["evidence_matches_conversation"] = item["evidence"] in conversation
            if require_exact_evidence and not item["evidence_matches_conversation"]:
                raise ValueError("Feedback evidence must be an exact span from the conversation")
    return items


def _select_candidate(data: dict[str, Any], allowed: set[str]) -> str:
    selected = data.get("selected_candidate_id")
    if selected not in allowed:
        raise ValueError("Reranker selected an unknown candidate ID")
    return selected


def run_rq1(
    *,
    project_root: Path,
    input_path: Path,
    metadata_path: Path,
    output_path: Path,
    model: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    auxiliary_base_url: str | None = None,
    auxiliary_model: str | None = None,
    auxiliary_api_key_env: str = "AUX_API_KEY",
    allow_external: bool = False,
    gpu_index: int | None = 5,
    partition: str = "development",
    methods: list[str] | None = None,
    n_values: list[int] | None = None,
    budget_file: Path | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    hosted_auxiliary_concurrency: int | None = None,
    limit: int | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = 282,
    gpu_hour_usd: float = 1.0,
    auxiliary_input_usd_per_million: float = 0.0,
    auxiliary_output_usd_per_million: float = 0.0,
    timeout: float = 300,
    phase: str = "complete",
    request_log_path: Path | None = None,
    resume: bool = False,
    model_revision: str | None = None,
    serving_fingerprint: str | None = None,
    tokenizer_path: Path | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    local_output_cap_retries: int = 0,
) -> dict[str, Any]:
    if phase not in {"drafts", "complete"}:
        raise ValueError("Phase must be drafts or complete")
    if partition not in {"development", "evaluation"}:
        raise ValueError("Partition must be development or evaluation")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"Concurrency must be between 1 and {MAX_CONCURRENCY}")
    if hosted_auxiliary_concurrency is not None and (
        type(hosted_auxiliary_concurrency) is not int
        or not 1 <= hosted_auxiliary_concurrency <= MAX_CONCURRENCY
    ):
        raise ValueError(f"Hosted auxiliary concurrency must be between 1 and {MAX_CONCURRENCY}")
    if limit is not None and (limit < 1 or partition == "evaluation"):
        raise ValueError("--limit is for development smoke runs; evaluation must cover all inputs")
    if max_tokens < 1 or gpu_hour_usd < 0:
        raise ValueError("max_tokens must be positive and GPU rate cannot be negative")
    if type(local_output_cap_retries) is not int or not 0 <= local_output_cap_retries <= 3:
        raise ValueError("local_output_cap_retries must be between zero and three")
    if auxiliary_input_usd_per_million < 0 or auxiliary_output_usd_per_million < 0:
        raise ValueError("Auxiliary token rates cannot be negative")
    for name, value in (
        ("gpu_hour_usd", gpu_hour_usd),
        ("auxiliary_input_usd_per_million", auxiliary_input_usd_per_million),
        ("auxiliary_output_usd_per_million", auxiliary_output_usd_per_million),
    ):
        validate_number(value, name)
    validate_number(temperature, "temperature", maximum=2)
    validate_number(timeout, "timeout", minimum=0.001)

    base_url = _validate_local_url(base_url)
    auxiliary_base_url = auxiliary_base_url or base_url
    inputs = read_jsonl(input_path)
    if limit is not None:
        inputs = inputs[:limit]
    if not inputs:
        raise ValueError("No RQ1 inputs found")
    if partition == "evaluation" and len(inputs) != 364:
        raise ValueError("RQ1 evaluation runs must cover all 364 frozen conversations")
    metadata_rows_all = read_jsonl(metadata_path)
    metadata_rows = {row["example_id"]: row for row in metadata_rows_all}
    if len(metadata_rows) != len(metadata_rows_all):
        raise ValueError("Metadata file contains duplicate IDs")
    input_ids = [row.get("example_id") for row in inputs]
    if any(not isinstance(value, str) or not value for value in input_ids) or len(
        set(input_ids)
    ) != len(input_ids):
        raise ValueError("RQ1 inputs must have unique non-empty example IDs")
    missing = set(input_ids) - metadata_rows.keys()
    if missing:
        raise ValueError(f"Metadata missing for RQ1 examples: {sorted(missing)[:10]}")
    selected_metadata = [metadata_rows[example_id] for example_id in input_ids]
    for row in selected_metadata:
        actual_partition = row.get("study", {}).get("partition")
        if actual_partition != partition:
            raise ValueError(
                f"Example {row['example_id']} is in partition {actual_partition!r}, "
                f"not {partition!r}"
            )
    methods = methods or sorted(RQ1_METHODS)
    if not methods or not set(methods) <= RQ1_METHODS:
        raise ValueError(f"Methods must be selected from {sorted(RQ1_METHODS)}")
    if len(methods) != len(set(methods)):
        raise ValueError("Each RQ1 method may be selected only once")
    uses_auxiliary = phase == "complete" and bool(set(methods) & {"refinement", "best_of_n"})
    allowed_in_config = (
        read_json(project_root / "configs/cohort_v1.json").get("external_api_allowed") is True
    )
    auxiliary_is_local = _is_local_url(auxiliary_base_url)
    if uses_auxiliary:
        auxiliary_base_url, auxiliary_is_local = _validate_aux_endpoint(
            base_url=auxiliary_base_url,
            api_key_env=auxiliary_api_key_env,
            allow_external=allow_external,
            config_external_allowed=allowed_in_config,
            metadata_rows=selected_metadata,
        )
    if (
        uses_auxiliary
        and auxiliary_is_local
        and auxiliary_base_url != base_url
        and gpu_index is not None
    ):
        raise ValueError(
            "GPU measurement for local auxiliary calls requires the generator endpoint; "
            "use --no-gpu-measurement for a smoke with a separate local auxiliary server"
        )
    if (
        uses_auxiliary
        and not auxiliary_is_local
        and not (auxiliary_input_usd_per_million > 0 or auxiliary_output_usd_per_million > 0)
    ):
        raise ValueError("Set non-zero auxiliary input/output token rates for hosted APIs")

    if "best_of_n" in methods and temperature == 0:
        raise ValueError("Best-of-N sampling requires a positive temperature")
    if budget_file is not None and "best_of_n" not in methods:
        raise ValueError("A frozen budget file is only meaningful for best_of_n runs")
    frozen = None
    if "best_of_n" in methods:
        if budget_file is not None:
            frozen = read_json(budget_file)
            if frozen.get("budget_version") != RQ1_RUNNER_VERSION:
                raise ValueError("Frozen budget uses a stale RQ1 protocol; regenerate it")
            if frozen.get("budget_basis") != RQ1_BUDGET_BASIS:
                raise ValueError("Frozen budget must use generated-note counts, not USD targets")
            frozen_payload = dict(frozen)
            recorded_budget_hash = frozen_payload.pop("budget_sha256", None)
            if recorded_budget_hash != stable_hash(frozen_payload):
                raise ValueError("Frozen best-of-N budget checksum is invalid")
            if frozen.get("partition") != "development":
                raise ValueError("Best-of-N budgets must be frozen on development data")
            if frozen.get("model") != model and model is not None:
                raise ValueError("Frozen best-of-N budgets were calibrated for a different model")
            frozen_ns = [item["n"] for item in frozen.get("selected_budgets", [])]
            if any(type(n) is not int for n in frozen_ns) or frozen_ns != list(RQ1_NOTE_BUDGETS):
                raise ValueError("Budget file must contain fixed N values 2, 4, and 8")
            if n_values is not None and n_values != frozen_ns:
                raise ValueError("Requested N values differ from the fixed budget file")
            n_values = frozen_ns
    n_values = list(RQ1_NOTE_BUDGETS) if n_values is None else n_values
    if "best_of_n" in methods:
        if not n_values or any(type(n) is not int or n not in RQ1_NOTE_BUDGETS for n in n_values):
            raise ValueError("Best-of-N values must be fixed note-count budgets from 2, 4, and 8")
        if len(n_values) != len(set(n_values)):
            raise ValueError("Best-of-N values cannot contain duplicates")
        n_values = sorted(n_values)
        if partition == "evaluation" and n_values != list(RQ1_NOTE_BUDGETS):
            raise ValueError("RQ1 evaluation requires all fixed N values: 2, 4, and 8")
    else:
        n_values = []
    if partition == "evaluation" and temperature != DEFAULT_TEMPERATURE:
        raise ValueError("RQ1 evaluation uses temperature 0.8 for every note generator")
    if budget_file is not None and limit is not None:
        raise ValueError("A frozen budget file cannot be used for a limited smoke run")

    model = model or _discover_model(base_url, timeout)
    if frozen is not None and frozen.get("model") != model:
        raise ValueError("Frozen best-of-N budgets were calibrated for a different model")
    model_role = _proposal_model_role(model)
    auxiliary_model = auxiliary_model or (model if auxiliary_is_local else None)
    if uses_auxiliary and auxiliary_model is None:
        raise ValueError("Specify --auxiliary-model for hosted auxiliary model calls")
    if partition == "evaluation":
        if model_role.startswith("proposal_direct_only_model"):
            if set(methods) != {"direct"}:
                raise ValueError(
                    f"{model} is a proposal direct-only model; evaluation may include direct only"
                )
        elif set(methods) != RQ1_METHODS:
            raise ValueError(
                "Full-method RQ1 evaluation must include direct, refinement, and best_of_n"
            )
        if (
            uses_auxiliary
            and set(methods) == RQ1_METHODS
            and (auxiliary_is_local or not _is_proposal_auxiliary_model(auxiliary_model))
        ):
            raise ValueError(
                "Proposal RQ1 evaluation requires hosted GPT-6 Luna for feedback and reranking"
            )
    auxiliary_key_env = "VLLM_API_KEY" if auxiliary_is_local else auxiliary_api_key_env
    auxiliary_concurrency = (
        concurrency if auxiliary_is_local else hosted_auxiliary_concurrency or concurrency
    )
    auxiliary_concurrency_settings = (
        {"hosted_auxiliary_concurrency": auxiliary_concurrency}
        if auxiliary_concurrency != concurrency
        else {}
    )
    by_id: dict[str, dict[str, Any]] = {}
    for row in inputs:
        conversation = row.get("conversation", {}).get("raw_text")
        if not isinstance(conversation, str) or not conversation.strip():
            raise ValueError(f"Conversation text missing for {row['example_id']}")
        metadata = metadata_rows[row["example_id"]]
        source = metadata.get("source", {})
        dataset = source.get("dataset") or row["example_id"].split(":", 1)[0]
        subset = (source.get("dataset_metadata") or {}).get("subset")
        prompt_id, system_prompt = _select_prompt(dataset, subset)
        by_id[row["example_id"]] = {
            "input": row,
            "conversation": conversation,
            "dataset": dataset,
            "source_subtype": subset,
            "prompt_id": prompt_id,
            "system_prompt": system_prompt,
        }

    if budget_file is not None:
        calibration = frozen.get("calibration_configuration", {})
        current_configuration = {
            "rq1_runner_version": RQ1_RUNNER_VERSION,
            "auxiliary_prompt_sha256": {
                "feedback": stable_hash(FEEDBACK_PROMPT),
                "revision": stable_hash(REVISION_INSTRUCTIONS),
                "rerank": stable_hash(RERANK_PROMPT),
            },
            "model": model,
            "auxiliary_model": auxiliary_model,
            "generator_base_url": base_url,
            "auxiliary_base_url": auxiliary_base_url,
            "auxiliary_is_local": auxiliary_is_local,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256_by_id": {
                prompt_id: stable_hash(prompt)
                for prompt_id, prompt in sorted(PROMPT_TEMPLATES.items())
            },
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "concurrency": concurrency,
            **auxiliary_concurrency_settings,
            "gpu_index": gpu_index,
            "gpu_hour_usd": gpu_hour_usd,
            "auxiliary_input_usd_per_million": auxiliary_input_usd_per_million,
            "auxiliary_output_usd_per_million": auxiliary_output_usd_per_million,
        }
        if calibration != current_configuration:
            raise ValueError(
                "Evaluation settings differ from development budget calibration; "
                "use the frozen model, prompts, sampling, concurrency, hardware, and rates"
            )

    if output_path.exists() and not resume:
        raise ValueError("Output already exists; choose a new path or explicitly --resume")
    request_log_path = request_log_path or output_path.with_suffix(
        output_path.suffix + ".requests.jsonl"
    )
    request_log = RequestLog(
        request_log_path,
        {
            "rq1_runner_version": RQ1_RUNNER_VERSION,
            "model": model,
            "model_revision": model_revision,
            "serving_fingerprint": serving_fingerprint,
            "generator_base_url": base_url,
            "input_sha256": sha256_file(input_path),
            "generation_metadata_sha256": stable_hash(
                [
                    {
                        **row,
                        "study": {
                            k: v
                            for k, v in row.get("study", {}).items()
                            if k != "external_api_allowed"
                        },
                    }
                    for row in selected_metadata
                ]
            ),
            "selected_input_sha256": stable_hash(inputs),
            "partition": partition,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": stable_hash(PROMPT_TEMPLATES),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "concurrency": concurrency,
            **auxiliary_concurrency_settings,
            "gpu_index": gpu_index,
            "gpu_hour_usd": gpu_hour_usd,
            "max_model_len": max_model_len,
            "tokenizer_path": str(tokenizer_path.resolve()) if tokenizer_path else None,
            "methods": sorted(methods),
            "n_values": n_values,
            "sampler": {"top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0},
            **(
                {"local_output_cap_retries": local_output_cap_retries}
                if local_output_cap_retries
                else {}
            ),
        },
        resume=resume,
    )
    try:
        if tokenizer_path:
            request_log.request_guard = tokenizer_guard(tokenizer_path, max_model_len)
        if uses_auxiliary:
            request_log.bind_auxiliary(
                {
                    "model": auxiliary_model,
                    "base_url": auxiliary_base_url,
                    "feedback_prompt_sha256": stable_hash(FEEDBACK_PROMPT),
                    "revision_instructions_sha256": stable_hash(REVISION_INSTRUCTIONS),
                    "rerank_prompt_sha256": stable_hash(RERANK_PROMPT),
                    "input_usd_per_million": auxiliary_input_usd_per_million,
                    "output_usd_per_million": auxiliary_output_usd_per_million,
                    "temperature": 0.0,
                }
            )

        ids = [row["example_id"] for row in inputs]
        started_at = datetime.now(timezone.utc).isoformat()
        all_started = time.monotonic()
        stage_manifests: list[dict[str, Any]] = []

        def generate_candidate(task: tuple[str, int, str]) -> dict[str, Any]:
            example_id, draw, seed_scope = task
            info = by_id[example_id]
            seed_value = _stable_seed(seed, example_id, f"{seed_scope}-draft-{draw}")
            start = time.monotonic()
            result = _call_chat(
                base_url=base_url,
                model=model,
                messages=[
                    {"role": "system", "content": info["system_prompt"]},
                    {
                        "role": "user",
                        "content": "Write the clinical note in the reference style requested above "
                        "from this conversation:\n\n" + info["conversation"],
                    },
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed_value,
                timeout=timeout,
                api_key_env="VLLM_API_KEY",
                local=True,
                length_retries=local_output_cap_retries,
            )
            result["latency_seconds"] = result.get("latency_seconds") or round(
                time.monotonic() - start, 3
            )
            result["candidate_id"] = f"candidate-{draw}"
            return result

        base_tasks = [(example_id, 0, "shared") for example_id in ids]
        first_drafts, first_manifest = _measure_stage(
            "shared_first_draft",
            base_tasks,
            generate_candidate,
            concurrency=concurrency,
            gpu_index=gpu_index,
            request_log=request_log,
        )
        stage_manifests.append(first_manifest)
        first_by_id = dict(zip(ids, first_drafts, strict=True))

        bestn_pools: dict[int, dict[str, list[dict[str, Any]]]] = {}
        max_n = max(n_values, default=1)
        if "best_of_n" in methods and max_n > 1:
            tasks = [
                (example_id, draw, "best_of_n_shared")
                for draw in range(1, max_n)
                for example_id in ids
            ]
            results, draw_manifest = _measure_stage(
                f"best_of_n_shared_candidate_pool_max{max_n}",
                tasks,
                generate_candidate,
                concurrency=concurrency,
                gpu_index=gpu_index,
                request_log=request_log,
            )
            stage_manifests.append(draw_manifest)
            draws_by_id: dict[str, list[dict[str, Any]]] = {example_id: [] for example_id in ids}
            for task, result in zip(tasks, results, strict=True):
                draws_by_id[task[0]].append(result)
            for n in n_values:
                for example_id in ids:
                    bestn_pools.setdefault(n, {})[example_id] = [
                        first_by_id[example_id],
                        *draws_by_id[example_id][: n - 1],
                    ]

        feedback_by_id: dict[str, dict[str, Any]] = {}
        revision_by_id: dict[str, dict[str, Any]] = {}
        if phase == "complete" and "refinement" in methods:

            def request_feedback(example_id: str) -> dict[str, Any]:
                info = by_id[example_id]
                draft = first_by_id[example_id]
                start = time.monotonic()
                call = _call_chat(
                    base_url=auxiliary_base_url,
                    model=auxiliary_model,
                    messages=feedback_messages(
                        FEEDBACK_PROMPT, info["conversation"], draft["text"]
                    ),
                    temperature=0.0,
                    max_tokens=2048,
                    seed=None,
                    timeout=timeout,
                    api_key_env=auxiliary_key_env,
                    local=auxiliary_is_local,
                    json_mode=True,
                    response_schema=feedback_schema(info["conversation"], draft["text"])
                    if not auxiliary_is_local
                    else None,
                )
                call["latency_seconds"] = call.get("latency_seconds") or round(
                    time.monotonic() - start, 3
                )
                if not auxiliary_is_local and not any(call["usage"].values()):
                    raise ValueError(
                        "Hosted auxiliary response omitted token usage needed for costing"
                    )
                call["feedback"] = _feedback_items(
                    _parse_json_object(call["text"]),
                    info["conversation"],
                    require_exact_evidence=not auxiliary_is_local,
                    draft=draft["text"],
                )
                return call

            feedback_results, feedback_manifest = _measure_stage(
                "refinement_feedback",
                ids,
                request_feedback,
                concurrency=auxiliary_concurrency,
                gpu_index=gpu_index if auxiliary_is_local else None,
                request_log=request_log,
            )
            stage_manifests.append(feedback_manifest)
            feedback_by_id = dict(zip(ids, feedback_results, strict=True))

            def revise_note(example_id: str) -> dict[str, Any]:
                info = by_id[example_id]
                draft = first_by_id[example_id]
                feedback = feedback_by_id[example_id]
                start = time.monotonic()
                result = _call_chat(
                    base_url=base_url,
                    model=model,
                    messages=revision_messages(
                        info["system_prompt"],
                        info["conversation"],
                        draft["text"],
                        feedback["feedback"],
                    ),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=_stable_seed(seed, example_id, "revision"),
                    timeout=timeout,
                    api_key_env="VLLM_API_KEY",
                    local=True,
                    length_retries=local_output_cap_retries,
                )
                result["latency_seconds"] = result.get("latency_seconds") or round(
                    time.monotonic() - start, 3
                )
                return result

            revision_results, revision_manifest = _measure_stage(
                "refinement_revision",
                ids,
                revise_note,
                concurrency=concurrency,
                gpu_index=gpu_index,
                request_log=request_log,
            )
            stage_manifests.append(revision_manifest)
            revision_by_id = dict(zip(ids, revision_results, strict=True))

        rerank_by_n: dict[int, dict[str, dict[str, Any]]] = {}
        if phase == "complete" and "best_of_n" in methods:
            for n in n_values:

                def rerank(example_id: str, n_candidates: int = n) -> dict[str, Any]:
                    info = by_id[example_id]
                    pool = bestn_pools[n_candidates][example_id]
                    candidates = [
                        {"candidate_id": item["candidate_id"], "note": item["text"]}
                        for item in pool
                    ]
                    start = time.monotonic()
                    result = _call_chat(
                        base_url=auxiliary_base_url,
                        model=auxiliary_model,
                        messages=[
                            {"role": "system", "content": RERANK_PROMPT},
                            {
                                "role": "user",
                                "content": "Dataset-specific note instructions:\n"
                                + info["system_prompt"]
                                + "\n\nConversation:\n"
                                + info["conversation"]
                                + "\n\nCandidate notes:\n"
                                + json.dumps(candidates, ensure_ascii=False),
                            },
                        ],
                        temperature=0.0,
                        max_tokens=256,
                        seed=None,
                        timeout=timeout,
                        api_key_env=auxiliary_key_env,
                        local=auxiliary_is_local,
                        json_mode=True,
                    )
                    result["latency_seconds"] = result.get("latency_seconds") or round(
                        time.monotonic() - start, 3
                    )
                    if not auxiliary_is_local and not any(result["usage"].values()):
                        raise ValueError(
                            "Hosted reranker response omitted usage needed for costing"
                        )
                    result["selected_candidate_id"] = _select_candidate(
                        _parse_json_object(result["text"]),
                        {item["candidate_id"] for item in pool},
                    )
                    result["candidate_pool"] = pool
                    return result

                rerank_results, rerank_manifest = _measure_stage(
                    f"best_of_n_rerank_n{n}",
                    ids,
                    rerank,
                    concurrency=auxiliary_concurrency,
                    gpu_index=gpu_index if auxiliary_is_local else None,
                    request_log=request_log,
                )
                stage_manifests.append(rerank_manifest)
                rerank_by_n[n] = dict(zip(ids, rerank_results, strict=True))

        results: list[dict[str, Any]] = []
        common_gpu = {
            example_id: first_by_id[example_id]["gpu_seconds_allocated"] for example_id in ids
        }
        for example_id in ids:
            info = by_id[example_id]
            first = first_by_id[example_id]
            if phase == "drafts":
                pool = bestn_pools.get(max_n, {}).get(example_id, [first])
                results.append(
                    {
                        "artifact_type": "rq1_draft_pool",
                        "example_id": example_id,
                        "dataset": info["dataset"],
                        "model": model,
                        "prompt_version": PROMPT_VERSION,
                        "prompt_id": info["prompt_id"],
                        "input_sha256": stable_hash(info["conversation"]),
                        "candidate_count": len(pool),
                        "candidates": pool,
                    }
                )
                continue
            started = first["latency_seconds"]
            shared_usage = first["usage"]
            if "direct" in methods:
                results.append(
                    _condition_row(
                        info=info,
                        model=model,
                        method="direct",
                        condition="direct",
                        note=first["text"],
                        usage=shared_usage,
                        auxiliary_usage={"input_tokens": 0, "output_tokens": 0},
                        gpu_seconds=common_gpu[example_id],
                        api_cost_usd=0.0,
                        latency=started,
                        candidate_pool=[first],
                        selected_candidate_id="candidate-0",
                        request_config={
                            "temperature": temperature,
                            "seed": first.get("seed", seed),
                            "max_tokens": first.get("request_parameters", {}).get(
                                "max_tokens", max_tokens
                            ),
                        },
                    )
                )
            if "refinement" in methods:
                feedback, revision = feedback_by_id[example_id], revision_by_id[example_id]
                aux_usage = feedback["usage"]
                api_cost = _api_cost(
                    aux_usage
                    if not auxiliary_is_local
                    else {"input_tokens": 0, "output_tokens": 0},
                    auxiliary_input_usd_per_million,
                    auxiliary_output_usd_per_million,
                )
                gpu_seconds = _sum_gpu_seconds(
                    common_gpu[example_id],
                    feedback.get("gpu_seconds_allocated") if auxiliary_is_local else 0.0,
                    revision.get("gpu_seconds_allocated"),
                )
                results.append(
                    _condition_row(
                        info=info,
                        model=model,
                        method="refinement",
                        condition="refinement",
                        note=revision["text"],
                        usage=_add_usage(shared_usage, revision["usage"]),
                        auxiliary_usage=aux_usage,
                        gpu_seconds=gpu_seconds,
                        api_cost_usd=api_cost,
                        latency=started + feedback["latency_seconds"] + revision["latency_seconds"],
                        candidate_pool=[first],
                        selected_candidate_id="revision-1",
                        feedback=feedback["feedback"],
                        component_requests={"feedback": feedback, "revision": revision},
                        request_config={
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "seed": revision.get("seed"),
                        },
                    )
                )
            if "best_of_n" in methods:
                for n in n_values:
                    ranked = rerank_by_n[n][example_id]
                    pool = ranked["candidate_pool"]
                    selected = next(
                        item
                        for item in pool
                        if item["candidate_id"] == ranked["selected_candidate_id"]
                    )
                    draft_usage = _add_usage(*(item["usage"] for item in pool))
                    aux_usage = ranked["usage"]
                    api_cost = _api_cost(
                        aux_usage
                        if not auxiliary_is_local
                        else {"input_tokens": 0, "output_tokens": 0},
                        auxiliary_input_usd_per_million,
                        auxiliary_output_usd_per_million,
                    )
                    draft_gpu = _sum_gpu_seconds(*(item["gpu_seconds_allocated"] for item in pool))
                    gpu_seconds = _sum_gpu_seconds(
                        draft_gpu,
                        ranked.get("gpu_seconds_allocated") if auxiliary_is_local else 0.0,
                    )
                    extra_latency = max(
                        (item["latency_seconds"] for item in pool),
                        default=0.0,
                    )
                    results.append(
                        _condition_row(
                            info=info,
                            model=model,
                            method="best_of_n",
                            condition=f"best_of_n_n{n}",
                            note=selected["text"],
                            usage=draft_usage,
                            auxiliary_usage=aux_usage,
                            gpu_seconds=gpu_seconds,
                            api_cost_usd=api_cost,
                            latency=extra_latency + ranked["latency_seconds"],
                            candidate_pool=pool,
                            selected_candidate_id=selected["candidate_id"],
                            target_multiplier=float(n),
                            component_requests={
                                "rerank": {k: v for k, v in ranked.items() if k != "candidate_pool"}
                            },
                            request_config={
                                "temperature": temperature,
                                "max_tokens": max_tokens,
                                "n_candidates": n,
                                "selection_model": auxiliary_model,
                            },
                        )
                    )

        elapsed = time.monotonic() - all_started
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(output_path, results)
        expected = 40 if partition == "development" else 364
        selected_ids_hash = stable_hash(sorted(ids))
        manifest = {
            "rq1_manifest_version": RQ1_RUNNER_VERSION,
            "rq1_runner_version": RQ1_RUNNER_VERSION,
            "proposal": "ECS 282 Test-Time Scaling and Speculative Decoding "
            "for SOAP Note Generation",
            "research_question": "RQ1",
            "partition": partition,
            "phase": phase,
            "output_kind": "draft_pool" if phase == "drafts" else "final_condition_notes",
            "request_log": str(request_log_path.resolve()),
            "request_log_sha256": sha256_file(request_log_path),
            "request_log_attempt_count": request_log.attempts,
            "physical_request_summary": request_log.summary(),
            "output_token_limit_overrides": request_log.output_token_limit_overrides,
            "local_output_cap_retries": local_output_cap_retries,
            "reused_operation_count": request_log.reused,
            "model_revision": model_revision,
            "max_model_len": max_model_len,
            "is_smoke_or_partial": len(ids) != expected,
            "expected_partition_count": expected,
            "input_path": str(input_path.resolve()),
            "input_sha256": sha256_file(input_path),
            "metadata_path": str(metadata_path.resolve()),
            "metadata_sha256": sha256_file(metadata_path),
            "selected_ids_sha256": selected_ids_hash,
            "input_count": len(ids),
            "model": model,
            "generator_base_url": base_url,
            "auxiliary_model": auxiliary_model,
            "auxiliary_base_url": auxiliary_base_url,
            "auxiliary_is_local": auxiliary_is_local,
            "prompt_version": PROMPT_VERSION,
            "auxiliary_prompt_sha256": {
                "feedback": stable_hash(FEEDBACK_PROMPT),
                "revision": stable_hash(REVISION_INSTRUCTIONS),
                "rerank": stable_hash(RERANK_PROMPT),
            },
            "prompt_sha256_by_id": {
                prompt_id: stable_hash(prompt)
                for prompt_id, prompt in sorted(PROMPT_TEMPLATES.items())
            },
            "methods": methods,
            "n_values": n_values,
            "budget_basis": RQ1_BUDGET_BASIS,
            "fixed_note_budgets": list(RQ1_NOTE_BUDGETS),
            "protocol_amendment": "N=2/4/8 counts generated candidate notes instead of targeting "
            "measured dollar-cost multiples; no target is adjusted to refinement cost.",
            "gpu_index": gpu_index,
            "budget_file": str(budget_file.resolve()) if budget_file else None,
            "budget_file_sha256": sha256_file(budget_file) if budget_file else None,
            "sampling": {"temperature": temperature, "max_tokens": max_tokens, "seed": seed},
            "concurrency": concurrency,
            **auxiliary_concurrency_settings,
            "gpu_hour_usd": gpu_hour_usd,
            "auxiliary_input_usd_per_million": auxiliary_input_usd_per_million,
            "auxiliary_output_usd_per_million": auxiliary_output_usd_per_million,
            "stage_measurements": stage_manifests,
            "latency_measurement": "Each HTTP request is timed with its own monotonic clock. "
            "Client queue wait is separate. Final method latency sums dependent request durations "
            "and uses max(candidate request durations) for each parallel best-of-N pool.",
            "measurement_limitations": [
                "GPU seconds are a utilization-integral estimate allocated by token count, not "
                "request-level CUDA profiling or allocated GPU wall time.",
                "Per-request latency includes server queueing and GPU contention at recorded load. "
                "It cannot be made load-independent. Reconstructed method critical paths exclude "
                "local experiment scheduling and are not separately timed policy deployments.",
                "Request retries may consume unreported provider tokens; billed usage is limited "
                "to successful API responses.",
            ],
            "elapsed_seconds": round(elapsed, 3),
            "output_path": str(output_path.resolve()),
            "output_sha256": sha256_file(output_path),
            "output_note_count": len(results) if phase == "complete" else 0,
            "output_pool_count": len(results) if phase == "drafts" else 0,
            "unique_note_generation_count": len(ids)
            * (max_n + int(phase == "complete" and "refinement" in methods)),
            "started_at_utc": started_at,
            "study_eligibility": {
                "proposal_full_method_models": ["Gemma 4 E4B IT", "Qwen3-4B"],
                "proposal_direct_only_models": ["Gemma 4 E2B IT", "Qwen3-8B"],
                "current_model_in_proposal_profile": model_role,
                "auxiliary_model_is_proposal_target": _is_proposal_auxiliary_model(
                    auxiliary_model or ""
                )
                and not auxiliary_is_local,
                "best_of_n_pools_are_nested": True,
                "external_api_allowed_in_cohort_config": allowed_in_config,
                "gpu_measurement": "nvidia-smi GPU utilization integral; apportioned by "
                "per-request tokens",
            },
        }
        manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
        write_json(manifest_path, manifest)
        return {
            "output_path": str(output_path.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "model": model,
            "input_count": len(ids),
            "output_note_count": len(results),
            "phase": phase,
            "conditions": sorted({row["condition"] for row in results})
            if phase == "complete"
            else [],
            "elapsed_seconds": round(elapsed, 3),
            "full_partition": len(ids) == expected,
        }
    finally:
        request_log.close()


def _proposal_model_role(model: str) -> str:
    normalized = model.casefold()
    if "gemma-4-e4b" in normalized or "qwen3-4b" in normalized:
        return "proposal_full_method_model"
    if "gemma-4-e2b" in normalized or "qwen3-8b" in normalized:
        return "proposal_direct_only_model; non-direct conditions are development smoke only"
    return "additional_model; freeze protocol before evaluation"


def _condition_row(
    *,
    info: dict[str, Any],
    model: str,
    method: str,
    condition: str,
    note: str,
    usage: dict[str, int],
    auxiliary_usage: dict[str, int],
    gpu_seconds: float | None,
    api_cost_usd: float,
    latency: float,
    candidate_pool: list[dict[str, Any]],
    selected_candidate_id: str,
    request_config: dict[str, Any],
    feedback: list[dict[str, Any]] | None = None,
    component_requests: dict[str, Any] | None = None,
    target_multiplier: float | None = None,
    target_budget_cost_usd: float | None = None,
    budget_target_matches_refinement: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": "2.0.0",
        "rq1_runner_version": RQ1_RUNNER_VERSION,
        "example_id": info["input"]["example_id"],
        "dataset": info["dataset"],
        "source_subtype": info["source_subtype"],
        "input_sha256": stable_hash(info["conversation"]),
        "model": model,
        "method": method,
        "condition": condition,
        "candidate_id": f"{model}::{condition}",
        "prompt_version": PROMPT_VERSION,
        "prompt_id": info["prompt_id"],
        "request": request_config,
        "generated_note": note,
        "candidate_pool": [
            {
                "candidate_id": item["candidate_id"],
                "note": item["text"],
                "usage": item["usage"],
                "latency_seconds": item["latency_seconds"],
                "stage_elapsed_seconds": item.get("stage_elapsed_seconds"),
                "execution_timing": item.get("execution_timing"),
                "telemetry": item.get("telemetry"),
                "seed": item.get("seed"),
                "response_id": item.get("response_id"),
                "request_parameters": item.get("request_parameters"),
                "reused_from_checkpoint": item.get("reused_from_checkpoint", False),
                "gpu_seconds_allocated": item["gpu_seconds_allocated"],
            }
            for item in candidate_pool
        ],
        "selected_candidate_id": selected_candidate_id,
        "budget_basis": RQ1_BUDGET_BASIS,
        "generation_note_count": 2 if method == "refinement" else len(candidate_pool),
        "feedback": feedback,
        "component_requests": component_requests or {},
        "latency_measurement": "request critical path excluding local experiment queue waits",
        "usage": usage,
        "auxiliary_token_usage": auxiliary_usage,
        "auxiliary_api_cost_usd": round(api_cost_usd, 9),
        "gpu_seconds": gpu_seconds,
        "latency_seconds": round(latency, 3),
        "target_budget_multiple": target_multiplier,
        "target_budget_cost_usd": target_budget_cost_usd,
        "budget_target_matches_refinement_cost": budget_target_matches_refinement,
        "status": "success",
    }


def _api_cost(usage: dict[str, int], input_rate: float, output_rate: float) -> float:
    return (
        usage.get("input_tokens", 0) * input_rate / 1_000_000
        + usage.get("output_tokens", 0) * output_rate / 1_000_000
    )


def freeze_rq1_budgets(
    *, pilot_path: Path, output_path: Path, target_multipliers: list[float] | None = None
) -> dict[str, Any]:
    """Snapshot the fixed note budgets and a complete development run; never select N by cost."""
    pilot_path = Path(pilot_path)
    manifest_path = pilot_path.with_suffix(pilot_path.suffix + ".manifest.json")
    if not manifest_path.exists():
        raise ValueError("Pilot run manifest is missing")
    manifest = read_json(manifest_path)
    if manifest.get("rq1_runner_version") != RQ1_RUNNER_VERSION:
        raise ValueError("Pilot manifest uses a stale RQ1 protocol; rerun the development pilot")
    if manifest.get("budget_basis") != RQ1_BUDGET_BASIS:
        raise ValueError("Pilot must use generated-note-count budgets")
    if manifest.get("sampling", {}).get("temperature") != DEFAULT_TEMPERATURE:
        raise ValueError("Fixed study protocol requires generator temperature 0.8")
    if manifest.get("partition") != "development":
        raise ValueError("RQ1 budget selection must use development data only")
    if manifest.get("is_smoke_or_partial"):
        raise ValueError("Budget selection requires the complete 40-example development partition")
    model_role = str(
        manifest.get("study_eligibility", {}).get("current_model_in_proposal_profile", "")
    )
    if model_role.startswith("proposal_direct_only_model"):
        raise ValueError("Proposal direct-only models cannot be calibrated for full-method RQ1")
    if manifest.get("auxiliary_is_local") or not _is_proposal_auxiliary_model(
        str(manifest.get("auxiliary_model", ""))
    ):
        raise ValueError("RQ1 budget calibration must use hosted GPT-6 Luna feedback/reranking")
    input_path = Path(manifest.get("input_path", ""))
    if not input_path.is_file() or sha256_file(input_path) != manifest.get("input_sha256"):
        raise ValueError("Pilot input file is missing or no longer matches its run manifest")
    metadata_path = Path(manifest.get("metadata_path", ""))
    if not metadata_path.is_file() or sha256_file(metadata_path) != manifest.get("metadata_sha256"):
        raise ValueError("Pilot metadata file is missing or no longer matches its run manifest")
    pilot_inputs = read_jsonl(input_path)
    pilot_input_ids = {row.get("example_id") for row in pilot_inputs}
    if len(pilot_inputs) != 40 or len(pilot_input_ids) != 40:
        raise ValueError("Budget selection requires the complete 40-example development input")
    if any(not isinstance(example_id, str) or not example_id for example_id in pilot_input_ids):
        raise ValueError("Development input contains a missing or invalid example ID")
    metadata_rows = read_jsonl(metadata_path)
    metadata = {row["example_id"]: row for row in metadata_rows}
    if len(metadata) != len(metadata_rows) or pilot_input_ids - metadata.keys():
        raise ValueError("Pilot metadata is incomplete or contains duplicate example IDs")
    if any(
        metadata[example_id].get("study", {}).get("partition") != "development"
        for example_id in pilot_input_ids
    ):
        raise ValueError("Pilot input contains records outside the development partition")
    rows = read_jsonl(pilot_path)
    if sha256_file(pilot_path) != manifest.get("output_sha256"):
        raise ValueError("Pilot output checksum does not match its run manifest")
    if len(rows) != manifest.get("output_note_count"):
        raise ValueError("Pilot output row count does not match its run manifest")
    if not rows or any(
        row.get("gpu_seconds") is not None
        and (
            isinstance(row["gpu_seconds"], bool)
            or not isinstance(row["gpu_seconds"], (int, float))
            or not math.isfinite(row["gpu_seconds"])
            or row["gpu_seconds"] < 0
        )
        or row.get("status") != "success"
        or not isinstance(row.get("generated_note"), str)
        or not row["generated_note"].strip()
        for row in rows
    ):
        raise ValueError(
            "Pilot must contain successful notes and valid resource measurements when provided"
        )
    unique_ids = {row.get("example_id") for row in rows}
    if (
        len(unique_ids) != 40
        or unique_ids != pilot_input_ids
        or stable_hash(sorted(unique_ids)) != manifest.get("selected_ids_sha256")
    ):
        raise ValueError("Pilot rows do not cover the full, manifest-matched 40-example dev set")
    model = manifest.get("model")
    if any(row.get("model") != model for row in rows):
        raise ValueError("Pilot rows have inconsistent generator model IDs")
    gpu_hour_usd = float(manifest.get("gpu_hour_usd", 1.0))

    def diagnostic_cost(condition: str) -> float | None:
        condition_rows = [row for row in rows if row["condition"] == condition]
        if not condition_rows or any(row.get("gpu_seconds") is None for row in condition_rows):
            return None
        return _mean_cost(condition_rows, gpu_hour_usd)

    direct_cost = diagnostic_cost("direct")
    refinement_cost = diagnostic_cost("refinement")
    bestn_costs = {}
    for row in rows:
        condition = row.get("condition", "")
        if condition.startswith("best_of_n_n"):
            n = int(condition.removeprefix("best_of_n_n"))
            bestn_costs[n] = diagnostic_cost(condition)
    if sorted(bestn_costs) != list(RQ1_NOTE_BUDGETS):
        raise ValueError("Development snapshot must include exactly N=2, 4, and 8")
    expected_conditions = {"direct", "refinement"} | {f"best_of_n_n{n}" for n in bestn_costs}
    if {row.get("condition") for row in rows} != expected_conditions:
        raise ValueError("Pilot contains unexpected or missing RQ1 conditions")
    counts = {condition: 0 for condition in expected_conditions}
    ids_by_condition: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        condition = row.get("condition")
        if condition in counts:
            counts[condition] += 1
            ids_by_condition[condition].add(row["example_id"])
    if any(count != 40 for count in counts.values()) or any(
        ids_by_condition[condition] != unique_ids for condition in expected_conditions
    ):
        raise ValueError("Every pilot condition must contain the same 40 development examples")
    targets = list(RQ1_NOTE_BUDGETS) if target_multipliers is None else target_multipliers
    if list(targets) != list(RQ1_NOTE_BUDGETS):
        raise ValueError("RQ1 note-count budgets are fixed at 2x, 4x, and 8x")
    selected = [
        {
            "budget_slot": index + 1,
            "target_multiplier": float(n),
            "generation_note_count": n,
            "target_cost_usd_per_note": None,
            "n": n,
            "development_mean_cost_usd_per_note": bestn_costs[n],
            "actual_multiple_of_direct": (
                round(bestn_costs[n] / direct_cost, 4)
                if bestn_costs[n] is not None and direct_cost is not None and direct_cost > 0
                else None
            ),
            "matches_refinement_cost_target": False,
        }
        for index, n in enumerate(RQ1_NOTE_BUDGETS)
    ]
    payload = {
        "budget_version": RQ1_RUNNER_VERSION,
        "budget_basis": RQ1_BUDGET_BASIS,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "partition": "development",
        "development_ids_sha256": manifest["selected_ids_sha256"],
        "calibration_configuration": {
            "rq1_runner_version": manifest["rq1_runner_version"],
            "auxiliary_prompt_sha256": manifest["auxiliary_prompt_sha256"],
            "model": manifest["model"],
            "auxiliary_model": manifest["auxiliary_model"],
            "generator_base_url": manifest["generator_base_url"],
            "auxiliary_base_url": manifest["auxiliary_base_url"],
            "auxiliary_is_local": manifest["auxiliary_is_local"],
            "prompt_version": manifest["prompt_version"],
            "prompt_sha256_by_id": manifest["prompt_sha256_by_id"],
            "temperature": manifest["sampling"]["temperature"],
            "max_tokens": manifest["sampling"]["max_tokens"],
            "seed": manifest["sampling"]["seed"],
            "concurrency": manifest["concurrency"],
            "gpu_index": manifest["gpu_index"],
            "gpu_hour_usd": manifest["gpu_hour_usd"],
            "auxiliary_input_usd_per_million": manifest["auxiliary_input_usd_per_million"],
            "auxiliary_output_usd_per_million": manifest["auxiliary_output_usd_per_million"],
        },
        "pilot_path": str(pilot_path.resolve()),
        "pilot_sha256": sha256_file(pilot_path),
        "pilot_manifest_sha256": sha256_file(manifest_path),
        "direct_mean_cost_usd_per_note": direct_cost,
        "refinement_mean_cost_usd_per_note": refinement_cost,
        "target_multipliers": targets,
        "selection": "Fixed N=2/4/8 generated-note budgets; observed dollar costs are diagnostic "
        "only and never select N or adjust any budget to refinement cost.",
        "selected_budgets": selected,
    }
    payload["budget_sha256"] = stable_hash(payload)
    write_json(output_path, payload)
    return {"budget_path": str(output_path.resolve()), "selected_budgets": selected}


def _mean_cost(rows: list[dict[str, Any]], gpu_hour_usd: float) -> float:
    if not rows:
        raise ValueError("Pilot is missing a required RQ1 condition")
    costs = []
    for row in rows:
        gpu_seconds = row.get("gpu_seconds")
        api_cost = row.get("auxiliary_api_cost_usd", 0.0)
        if gpu_seconds is None:
            raise ValueError("Cannot calibrate a budget without measured GPU time")
        validate_number(gpu_seconds, "gpu_seconds")
        validate_number(api_cost, "auxiliary_api_cost_usd")
        costs.append(gpu_seconds / 3600 * gpu_hour_usd + api_cost)
    return statistics.mean(costs)
