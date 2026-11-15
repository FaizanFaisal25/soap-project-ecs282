"""Concurrent SOAP-note generation against a local vLLM OpenAI-compatible server."""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION
from .io import read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from .runtime import validate_number
from .telemetry import RequestLog, request_chat, utc_now

DEFAULT_BASE_URL = "http://127.0.0.1:8005/v1"
MAX_CONCURRENCY = 64
DEFAULT_CONCURRENCY = 64
DEFAULT_TEMPERATURE = 0.8
DEFAULT_MAX_TOKENS = 4096
DEFAULT_MAX_MODEL_LEN = 32768
PROMPT_VERSION = "example-style-v6"
# Structure reviewed against original references; all example patient facts are fictional.
_EXAMPLE_RULES = """Use only facts stated in the current conversation. Do not infer missing facts.
Preserve negation, uncertainty, medication details, and stated follow-up.
The fictional example demonstrates formatting only. Its patient facts are unrelated to the current
conversation. Never copy its symptoms, findings, diagnoses, or treatments unless the current
conversation independently states them. Return only the new note, without example tags or Markdown.

"""
_ACI_FORMAT = """Use uppercase section headings on their own lines, without colons, with blank lines
between headings and paragraph content. Start with CHIEF COMPLAINT, then HISTORY OF PRESENT ILLNESS
when supported. Include relevant history, stated medications/allergies, examination, results,
assessment, management, and follow-up. Omit sections that have no support in the conversation.
Use system labels inside the review-of-systems and examination sections, rather than replacing the
main sections with system headings. Keep each diagnosis with its management when multiple problems
are discussed. Do not impose a heading-count limit. Never add routine normal findings or
demographics.

"""
PROMPT_TEMPLATES = {
    "omi_health": """Write a clinical SOAP note in the format demonstrated below.
Use exactly four paragraphs in this order, beginning with the literal abbreviated labels S:, O:, A:,
and P:. Put each section's content on the same line as its label. Use narrative sentences within
sections, rather than bullets or expanded headings. Include all four sections; if a section has no
supported information, write "Not documented" after its label.
<example_note>
S: The patient reports a sore throat for two days and denies cough.
O: Temperature is 37 C. The lungs are clear on examination.
A: Viral upper respiratory infection.
P: Rest and fluids were advised, with follow-up if symptoms worsen.
</example_note>""",
    "primock57": """Write a concise UK primary-care consultation note in the format demonstrated
below. Use short narrative history or clinical shorthand, followed by supported background history,
impression, and plan. History can be unlabelled or introduced with History:, PC:, or HPC:; do not
require all three. Use compact labels such as PMH:, DH:, FH:, SH:, Ex:, Imp:, and Plan: when
relevant.
Put short content on the same line as its label; the plan may continue on following lines.
Do not require a fixed heading count or a four-section SOAP layout. Omit undocumented history and
unsupported examination findings rather than adding empty sections.
<example_note>
2/7 hx of sore throat. No cough. Drinking normally.

PMH: Asthma
DH: Salbutamol inhaler as needed
SH: Non-smoker

Ex: Temp 37 C. Chest clear.
Imp: Viral URTI

Plan:
Rest and fluids. To review if symptoms worsen.
</example_note>""",
    "aci_bench_aci": _ACI_FORMAT
    + """Write a clinical visit note in the format demonstrated below.
Use MEDICAL HISTORY, SURGICAL HISTORY, MEDICATIONS, SOCIAL HISTORY, FAMILY HISTORY,
REVIEW OF SYSTEMS, VITALS, PHYSICAL EXAM, and RESULTS when supplied. Use ASSESSMENT followed by
PLAN, or ASSESSMENT AND PLAN with numbered problems and supported Medical Reasoning:,
Medical Treatment:, Additional Testing:, and Patient Education and Counseling: details.
Use INSTRUCTIONS for explicit
follow-up. Patient Agreements: may be included when agreement is stated.
<example_note>
CHIEF COMPLAINT

Left ankle pain.

HISTORY OF PRESENT ILLNESS

The patient reports left ankle pain for three days after a long walk. No fall was reported.

REVIEW OF SYSTEMS

Musculoskeletal: Reports left ankle pain.

PHYSICAL EXAM

Musculoskeletal
Mild tenderness over the left ankle. No swelling.

RESULTS

Left ankle x-ray shows no fracture.

ASSESSMENT

Left ankle strain.

PLAN

The clinician advised rest and ice and avoiding activities that cause pain.

INSTRUCTIONS

Return in one week if symptoms have not improved.
</example_note>""",
    "aci_bench_virtassist": _ACI_FORMAT
    + """Write a clinical encounter note in the format demonstrated below.
Use REVIEW OF SYSTEMS, PHYSICAL EXAMINATION, VITALS REVIEWED, and RESULTS when supported.
Usually organize diagnoses under ASSESSMENT AND PLAN. For each problem, include only supported
Medical Reasoning:, Additional Testing:, Medical Treatment:, Patient Education and Counseling:,
and Specialist Referrals: details. These are labels within the problem's plan, not replacements for
the main note sections. Separate ASSESSMENT and PLAN is also acceptable. Include Patient Agreements:
only if the patient explicitly agreed; include follow-up when discussed.
<example_note>
CHIEF COMPLAINT

Left ankle pain.

HISTORY OF PRESENT ILLNESS

The patient reports three days of left ankle pain after a long walk. No fall was reported.

REVIEW OF SYSTEMS

Musculoskeletal: Reports left ankle pain.

PHYSICAL EXAMINATION

Musculoskeletal: Mild left ankle tenderness. No swelling.

RESULTS

Left ankle x-ray shows no fracture.

ASSESSMENT AND PLAN

1. Left ankle strain.
 Medical Reasoning: The clinician assessed the pain as a strain; x-ray showed no fracture.
 Medical Treatment: Rest and ice were advised.
 Patient Education and Counseling: Avoid activities that cause pain.

Follow up: Return in one week if symptoms have not improved.

Patient Agreements: The patient agreed with the plan.
</example_note>""",
    "aci_bench_virtscribe": _ACI_FORMAT
    + """Write a dictated clinical note in the format demonstrated below.
Use PAST HISTORY with Medical/Surgical subheadings, SOCIAL HISTORY, CURRENT MEDICATIONS, ALLERGIES,
VITALS, PHYSICAL EXAM, and RESULTS when supported. Use separate ASSESSMENT and PLAN sections.
List diagnoses under ASSESSMENT. With multiple problems, organize PLAN by diagnosis with narrative
management beneath each problem. Use INSTRUCTIONS for stated follow-up and patient instructions.
<example_note>
CHIEF COMPLAINT

Left ankle pain.

HISTORY OF PRESENT ILLNESS

The patient reports left ankle pain for three days after a long walk. No fall was reported.

PHYSICAL EXAM

Musculoskeletal
Mild left ankle tenderness. No swelling.

RESULTS

Left ankle x-ray shows no fracture.

ASSESSMENT

Left ankle strain.

PLAN

Left ankle strain
Rest and ice were advised. The patient was advised to avoid activities that cause pain.

INSTRUCTIONS

Return in one week if symptoms have not improved.
</example_note>""",
    "aci_bench": _ACI_FORMAT
    + """Write a clinical visit note in the format demonstrated below.
Use separate ASSESSMENT and PLAN sections, or a combined ASSESSMENT AND PLAN organized by problem.
Use INSTRUCTIONS for stated follow-up. Additional supported history, examination, and results
sections may be included. Do not force abbreviated SOAP headings.
<example_note>
CHIEF COMPLAINT

Left ankle pain.

HISTORY OF PRESENT ILLNESS

The patient reports left ankle pain for three days after a long walk.

PHYSICAL EXAM

Musculoskeletal: Mild left ankle tenderness. No swelling.

ASSESSMENT

Left ankle strain.

PLAN

Rest and ice were advised.

INSTRUCTIONS

Return in one week if symptoms have not improved.
</example_note>""",
}
PROMPT_TEMPLATES = {key: _EXAMPLE_RULES + prompt for key, prompt in PROMPT_TEMPLATES.items()}
ACI_PROMPT_KEYS = {
    "aci": "aci_bench_aci",
    "virtassist": "aci_bench_virtassist",
    "virtscribe": "aci_bench_virtscribe",
}
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _select_prompt(dataset: str, subset: str | None = None) -> tuple[str, str]:
    if dataset == "aci_bench":
        prompt_id = ACI_PROMPT_KEYS.get(subset, "aci_bench")
    elif dataset in {"omi_health", "primock57"}:
        prompt_id = dataset
    else:
        raise ValueError(f"No dataset-specific generation prompt is configured for {dataset!r}")
    return prompt_id, PROMPT_TEMPLATES[prompt_id]


def _validate_local_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ValueError("Generation is restricted to a local vLLM endpoint")
    if parsed.username or parsed.password:
        raise ValueError("Do not include credentials in the vLLM base URL")
    if parsed.query or parsed.fragment:
        raise ValueError("The vLLM base URL must not include a query string or fragment")
    return base_url.rstrip("/")


def _request_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 300,
    retries: int = 2,
    api_key_env: str = "VLLM_API_KEY",
) -> dict[str, Any]:
    validate_number(timeout, "timeout", minimum=0.001)
    if type(retries) is not int or retries < 0:
        raise ValueError("Retries must be a non-negative integer")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": "soap-data-pipeline/0.1"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    api_key = os.environ.get(api_key_env)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            if not isinstance(result, dict):
                raise ValueError("vLLM returned a non-object JSON response")
            return result
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS_CODES or attempt == retries:
                raise RuntimeError(f"vLLM returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise RuntimeError(f"vLLM request failed: {type(exc).__name__}") from None
        time.sleep(min(2**attempt, 8))
    raise RuntimeError("vLLM request failed after retries")


def _discover_model(base_url: str, timeout: float) -> str:
    response = _request_json(f"{base_url}/models", timeout=timeout, retries=0)
    models = response.get("data")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        raise ValueError(
            "Specify --model when the local vLLM server does not expose exactly one model"
        )
    model_id = models[0].get("id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("The local vLLM model listing did not include a model ID")
    return model_id


def _message_text(response: dict[str, Any]) -> tuple[str, str | None, dict[str, Any] | None]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("vLLM response did not include a completion choice")
    choice = choices[0]
    if choice.get("finish_reason") in {"length", "max_tokens", "content_filter"}:
        raise ValueError(f"Incomplete completion: finish_reason={choice['finish_reason']}")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("vLLM response choice did not include a message")
    content = message.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    else:
        text = ""
    if not text.strip():
        raise ValueError("vLLM returned an empty completion")
    usage = response.get("usage")
    return text.strip(), choice.get("finish_reason"), usage if isinstance(usage, dict) else None


def _completion_record(
    row: dict[str, Any],
    model: str,
    dataset: str,
    source_subtype: str | None,
    prompt_id: str,
    request_config: dict[str, Any],
    response: dict[str, Any],
    latency: float,
) -> dict[str, Any]:
    generated_text, finish_reason, usage = _message_text(response)
    return {
        "schema_version": SCHEMA_VERSION,
        "example_id": row["example_id"],
        "dataset": dataset,
        "source_subtype": source_subtype,
        "input_sha256": stable_hash(row["conversation"]["raw_text"]),
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "prompt_id": prompt_id,
        "budget_basis": "generated_note_count",
        "generation_note_count": 1,
        "request": request_config,
        "generated_note": generated_text,
        "finish_reason": finish_reason,
        "usage": usage,
        "latency_seconds": round(latency, 3),
        "response_id": response.get("id"),
        "returned_model": response.get("model"),
        "telemetry": response.get("_telemetry"),
        "status": "success",
    }


async def generate(
    *,
    input_path: Path,
    metadata_path: Path | None = None,
    output_path: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    limit: int | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = 300,
    retries: int = 2,
    seed: int = 282,
    request_log_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"Concurrency must be between 1 and {MAX_CONCURRENCY}")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be at least 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if retries < 0:
        raise ValueError("Retries cannot be negative")
    validate_number(temperature, "temperature", maximum=2)
    validate_number(timeout, "timeout", minimum=0.001)

    base_url = _validate_local_url(base_url)
    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"No generation inputs found in {input_path}")
    seen_ids: set[str] = set()
    for row in rows:
        example_id = row.get("example_id")
        conversation = row.get("conversation")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError("Each generation input must have a non-empty example_id")
        if example_id in seen_ids:
            raise ValueError(f"Duplicate generation input ID: {example_id}")
        seen_ids.add(example_id)
        if not isinstance(conversation, dict) or not isinstance(conversation.get("raw_text"), str):
            raise ValueError(f"Generation input has no conversation text: {example_id}")
        if not conversation["raw_text"].strip():
            raise ValueError(f"Generation input has empty conversation text: {example_id}")

    metadata_by_id = {}
    if metadata_path is not None:
        metadata_rows = read_jsonl(metadata_path)
        metadata_by_id = {row["example_id"]: row for row in metadata_rows if row.get("example_id")}
        if len(metadata_by_id) != len(metadata_rows):
            raise ValueError("Dataset metadata must have unique non-empty example IDs")
        missing_metadata = sorted(seen_ids - metadata_by_id.keys())
        if missing_metadata:
            raise ValueError(
                f"Dataset metadata is missing for {len(missing_metadata)} inputs; "
                f"examples={missing_metadata[:10]}"
            )
    prompt_info = {}
    for row in rows:
        example_id = row["example_id"]
        metadata = metadata_by_id.get(example_id, {})
        source = metadata.get("source", {})
        dataset = source.get("dataset") or example_id.split(":", 1)[0]
        dataset_metadata = source.get("dataset_metadata", {})
        subset = dataset_metadata.get("subset") if isinstance(dataset_metadata, dict) else None
        prompt_id, system_prompt = _select_prompt(dataset, subset)
        prompt_info[example_id] = {
            "dataset": dataset,
            "source_subtype": subset,
            "prompt_id": prompt_id,
            "system_prompt": system_prompt,
        }

    model = model or _discover_model(base_url, timeout)
    if output_path is None:
        safe_model = model.replace("/", "--")
        output_path = (
            input_path.parent.parent.parent
            / "generated"
            / f"soap_{safe_model}_c{concurrency}.jsonl"
        )

    if output_path.exists() and not resume:
        raise ValueError("Output already exists; choose a new path or explicitly --resume")
    request_log_path = request_log_path or output_path.with_suffix(
        output_path.suffix + ".requests.jsonl"
    )
    request_log = RequestLog(
        request_log_path,
        {
            "transport_version": 1,
            "model": model,
            "base_url": base_url,
            "selected_inputs_sha256": stable_hash(rows),
            "prompt_info_sha256": stable_hash(prompt_info),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "concurrency": concurrency,
            "retries": retries,
        },
        resume=resume,
    )

    endpoint = f"{base_url}/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)
    active_requests = 0
    max_in_flight = 0
    started = time.monotonic()
    started_at_utc = datetime.now(timezone.utc).isoformat()
    loop = asyncio.get_running_loop()

    async def submit(row: dict[str, Any], executor: ThreadPoolExecutor) -> dict[str, Any]:
        nonlocal active_requests, max_in_flight
        queued = time.monotonic()
        queued_utc = utc_now()
        async with semaphore:
            active_requests += 1
            max_in_flight = max(max_in_flight, active_requests)
            request_started = time.monotonic()
            operation_id = request_log.operation_id("direct", row["example_id"])
            cached = request_log.cached(operation_id)
            if cached is not None:
                active_requests -= 1
                return cached
            info = prompt_info[row["example_id"]]
            request_seed = (
                int(stable_hash([seed, row["example_id"], "direct"])[:8], 16) % 2147483647
            ) or 1
            request_config = {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_enabled": False,
                "seed": request_seed,
                "prompt_id": info["prompt_id"],
            }
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": info["system_prompt"]},
                    {
                        "role": "user",
                        "content": "Write the clinical note in the reference style requested "
                        "above from this conversation:\n\n" + row["conversation"]["raw_text"],
                    },
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "seed": request_seed,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }

            def invoke():
                context = {
                    "log": request_log,
                    "operation_id": operation_id,
                    "stage": "direct",
                    "example_id": row["example_id"],
                    "local": True,
                    "queued_at_utc": queued_utc,
                    "worker_started_at_utc": utc_now(),
                    "client_queue_seconds": time.monotonic() - queued,
                }
                response = request_chat(
                    endpoint, payload=payload, timeout=timeout, retries=retries, context=context
                )
                result = _completion_record(
                    row,
                    model,
                    info["dataset"],
                    info["source_subtype"],
                    info["prompt_id"],
                    request_config,
                    response,
                    response["_telemetry"]["request_wall_seconds"],
                )
                result["execution_timing"] = {k: v for k, v in context.items() if k != "log"}
                request_log.complete(operation_id, result)
                return result

            try:
                return await loop.run_in_executor(executor, invoke)
            except Exception as exc:
                request_log.append(
                    {
                        "event": "operation_failed",
                        "operation_id": operation_id,
                        "stage": "direct",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                return {
                    "schema_version": SCHEMA_VERSION,
                    "example_id": row["example_id"],
                    "input_sha256": stable_hash(row["conversation"]["raw_text"]),
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "dataset": info["dataset"],
                    "source_subtype": info["source_subtype"],
                    "prompt_id": info["prompt_id"],
                    "request": request_config,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                    "latency_seconds": round(time.monotonic() - request_started, 3),
                }
            finally:
                active_requests -= 1

    try:
        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="soap-vllm"
        ) as executor:
            results = await asyncio.gather(*(submit(row, executor) for row in rows))

        elapsed = time.monotonic() - started
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(output_path, results)
        successes = sum(result["status"] == "success" for result in results)
        errors = len(results) - successes
        manifest = {
            "manifest_version": 2,
            "request_log": str(request_log_path.resolve()),
            "request_log_sha256": sha256_file(request_log_path),
            "physical_request_summary": request_log.summary(),
            "input_path": str(input_path.resolve()),
            "input_file_sha256": sha256_file(input_path),
            "metadata_path": str(metadata_path.resolve()) if metadata_path else None,
            "metadata_file_sha256": sha256_file(metadata_path)
            if metadata_path is not None
            else None,
            "selected_input_hash": stable_hash(rows),
            "output_path": str(output_path.resolve()),
            "output_sha256": sha256_file(output_path),
            "model": model,
            "base_url": base_url,
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256_by_id": {
                prompt_id: stable_hash(prompt)
                for prompt_id, prompt in sorted(PROMPT_TEMPLATES.items())
            },
            "prompt_counts": dict(
                sorted(Counter(info["prompt_id"] for info in prompt_info.values()).items())
            ),
            "request": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_enabled": False,
            },
            "concurrency_limit": concurrency,
            "max_in_flight": max_in_flight,
            "budget_basis": "generated_note_count",
            "generation_note_count": 1,
            "input_count": len(rows),
            "success_count": successes,
            "error_count": errors,
            "elapsed_seconds": round(elapsed, 3),
            "requests_per_second": round(len(rows) / elapsed, 3) if elapsed else None,
            "started_at_utc": started_at_utc,
        }
        manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
        write_json(manifest_path, manifest)
        return {
            "output_path": str(output_path.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "model": model,
            "requested": len(rows),
            "successes": successes,
            "errors": errors,
            "concurrency_limit": concurrency,
            "max_in_flight": max_in_flight,
            "prompt_counts": manifest["prompt_counts"],
            "elapsed_seconds": round(elapsed, 3),
            "requests_per_second": manifest["requests_per_second"],
        }

    finally:
        request_log.close()
