"""Durable request traces and timed OpenAI-compatible chat transport.

No model calls are made when importing this module or opening a request log.
"""

from __future__ import annotations

import contextvars
import copy
import fcntl
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .io import read_jsonl, stable_hash
from .runtime import token_usage, validate_number

_CONTEXT: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "soap_request_context", default={}
)
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class ChatRequestError(RuntimeError):
    def __init__(self, error: str, attempts: list[dict[str, Any]]):
        super().__init__(f"Chat request failed: {error}")
        self.error = error
        self.attempts = attempts


_ENDPOINT_LIMITS: dict[str, threading.BoundedSemaphore] = {}
_ENDPOINT_LOCK = threading.Lock()
_TOKENIZER_INIT_LOCK = threading.Lock()


def configure_endpoint_limit(base_url: str, concurrency: int = 32) -> None:
    with _ENDPOINT_LOCK:
        _ENDPOINT_LIMITS.setdefault(base_url.rstrip("/"), threading.BoundedSemaphore(concurrency))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RequestLog:
    """Append and fsync events; retain completed operations for explicit resume."""

    def __init__(self, path: Path, configuration: dict[str, Any], *, resume: bool = False):
        self.path = Path(path)
        self.configuration = configuration
        self.configuration_sha256 = stable_hash(configuration)
        self.lock = threading.Lock()
        self.completed: dict[str, dict[str, Any]] = {}
        self.auxiliary_configuration_sha256: str | None = None
        self.attempts = 0
        self.reused = 0
        self.request_guard: Any = None
        self.output_token_limit_overrides: dict[str, int] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file_lock = self.path.with_suffix(self.path.suffix + ".lock").open("a")
        try:
            fcntl.flock(self.file_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file_lock.close()
            raise ValueError("Another process is already using this request log") from None
        if self.path.exists():
            if not resume:
                raise ValueError(f"Request log exists; use --resume or a new path: {self.path}")
            # An interrupted append may leave one partial tail; repair only that tail.
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):
                end = data.rfind(b"\n") + 1
                try:
                    json.loads(data[end:])
                except (ValueError, UnicodeDecodeError):
                    with self.path.open("r+b") as stream:
                        stream.truncate(end)
                        stream.flush()
                        os.fsync(stream.fileno())
                else:
                    with self.path.open("ab") as stream:
                        stream.write(b"\n")
            rows = read_jsonl(self.path)
            if not rows or rows[0].get("configuration_sha256") != self.configuration_sha256:
                raise ValueError("Resume configuration differs from the recorded run")
            for row in rows:
                if row.get("event") == "operation_completed":
                    if row.get("result_sha256") != stable_hash(row["result"]):
                        raise ValueError("Completed request checkpoint checksum is invalid")
                    self.completed[row["operation_id"]] = row["result"]
                elif row.get("event") == "auxiliary_configuration":
                    self.auxiliary_configuration_sha256 = row["configuration_sha256"]
                elif row.get("event") == "http_attempt_started":
                    self.attempts += 1
                elif row.get("event") == "output_token_limit_override":
                    self.output_token_limit_overrides[row["operation_id"]] = row["max_tokens"]
        else:
            self.append(
                {
                    "event": "run_configuration",
                    "configuration_sha256": self.configuration_sha256,
                    "configuration": configuration,
                }
            )

    def close(self) -> None:
        self.file_lock.close()

    def __del__(self):
        if hasattr(self, "file_lock"):
            self.file_lock.close()

    def append(self, row: dict[str, Any]) -> None:
        data = json.dumps({"logged_at_utc": utc_now(), **row}, ensure_ascii=False, allow_nan=False)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(data + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def bind_auxiliary(self, configuration: dict[str, Any]) -> None:
        digest = stable_hash(configuration)
        if self.auxiliary_configuration_sha256 not in {None, digest}:
            raise ValueError("Auxiliary configuration changed during resume")
        if self.auxiliary_configuration_sha256 is None:
            self.append(
                {
                    "event": "auxiliary_configuration",
                    "configuration_sha256": digest,
                    "configuration": configuration,
                }
            )
            self.auxiliary_configuration_sha256 = digest

    def operation_id(self, stage: str, task: Any) -> str:
        return stable_hash([self.configuration_sha256, stage, task])

    def approve_output_limit_retry(self, operation_id: str, max_tokens: int) -> None:
        """Record an explicit higher-limit exception for a failed, truncated operation."""
        if operation_id in self.completed:
            raise ValueError("A completed generation cannot receive a retry override")
        previous = self.output_token_limit_overrides.get(
            operation_id, self.configuration["max_tokens"]
        )
        if (
            type(max_tokens) is not int
            or not previous < max_tokens < self.configuration["max_model_len"]
        ):
            raise ValueError("Retry output limit must increase and fit inside the context window")
        failures = [
            row
            for row in read_jsonl(self.path)
            if row.get("event") == "http_attempt_finished"
            and row.get("operation_id") == operation_id
            and "finish_reason=length" in (row.get("error") or "")
        ]
        if not failures:
            raise ValueError("Higher-limit retries require a recorded truncated completion")
        self.append(
            {
                "event": "output_token_limit_override",
                "operation_id": operation_id,
                "example_id": failures[-1].get("example_id"),
                "previous_max_tokens": previous,
                "max_tokens": max_tokens,
                "reason": "Approved higher-limit retry of a truncated generation",
            }
        )
        self.output_token_limit_overrides[operation_id] = max_tokens

    def cached(self, operation_id: str) -> dict[str, Any] | None:
        with self.lock:
            result = self.completed.get(operation_id)
            if result is None:
                return None
            self.reused += 1
            return {**copy.deepcopy(result), "reused_from_checkpoint": True}

    def complete(self, operation_id: str, result: dict[str, Any]) -> None:
        saved = copy.deepcopy(result)
        self.append(
            {
                "event": "operation_completed",
                "operation_id": operation_id,
                "result_sha256": stable_hash(saved),
                "result": saved,
            }
        )
        with self.lock:
            self.completed[operation_id] = saved

    def summary(self) -> dict[str, Any]:
        """Physical HTTP usage; shared candidates are counted once, including failed attempts."""
        statuses: Counter = Counter()
        tokens = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "reasoning_output_tokens": 0,
        }
        latencies: dict[str, list[float]] = defaultdict(list)
        unknown_usage = 0
        attempts_started = 0
        attempts_finished = 0
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] == "http_attempt_started":
                    attempts_started += 1
                if row["event"] != "http_attempt_finished":
                    continue
                attempts_finished += 1
                statuses[row["status"]] += 1
                if row["status"] == "success":
                    latencies[row.get("stage", "generation")].append(row["response_seconds"])
                raw = row.get("usage_raw")
                if raw is None:
                    unknown_usage += 1
                    continue
                usage = token_usage(raw)
                for key in ("input_tokens", "output_tokens"):
                    tokens[key] += usage[key]
                tokens["cached_input_tokens"] += (
                    raw.get("prompt_tokens_details", {}).get("cached_tokens", 0) or 0
                    if isinstance(raw.get("prompt_tokens_details"), dict)
                    else 0
                )
                tokens["reasoning_output_tokens"] += (
                    raw.get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0
                    if isinstance(raw.get("completion_tokens_details"), dict)
                    else 0
                )
        return {
            "http_attempts_started": attempts_started,
            "http_attempts_finished": attempts_finished,
            "unfinished_attempts": attempts_started - attempts_finished,
            "attempt_status_counts": dict(statuses),
            "completed_operation_count": len(self.completed),
            "known_physical_token_usage": tokens,
            "attempts_with_unknown_usage": unknown_usage + attempts_started - attempts_finished,
            "per_request_response_latency_by_stage": {
                stage: {
                    "n": len(values),
                    "median_seconds": statistics.median(values),
                    "p95_seconds": sorted(values)[int(0.95 * (len(values) - 1))],
                }
                for stage, values in sorted(latencies.items())
            },
        }


@contextmanager
def request_context(context: dict[str, Any]) -> Iterator[None]:
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current_context() -> dict[str, Any]:
    return _CONTEXT.get()


def server_metrics_snapshot(log: RequestLog, stage: str, position: str) -> None:
    """Capture aggregate vLLM diagnostics with a GET, only during an executed run."""
    base_url = log.configuration["generator_base_url"].rstrip("/")
    url = base_url.removesuffix("/v1") + "/metrics"
    headers = {}
    key = os.environ.get("VLLM_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    event: dict[str, Any] = {
        "event": "server_metrics_snapshot",
        "stage": stage,
        "position": position,
        "endpoint": url,
    }
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=3) as r:
            raw = r.read().decode("utf-8")
        if "vllm:" not in raw:
            raise ValueError("Endpoint did not return vLLM Prometheus metrics")
        event.update({"status": "captured", "prometheus_text": raw})
    except (OSError, ValueError) as exc:
        event.update({"status": "unavailable", "error_type": type(exc).__name__})
    log.append(event)


def tokenizer_guard(tokenizer_path: Path, max_model_len: int):
    """Load only a cached tokenizer, then validate each actual local request."""
    # Transformers exposes AutoTokenizer through a lazy module; concurrent first imports
    # can see incomplete initialization. Serialize import and construction across jobs.
    with _TOKENIZER_INIT_LOCK:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    encoding_lock = threading.Lock()

    def check(payload: dict[str, Any]) -> dict[str, int]:
        with encoding_lock:
            tokens = tokenizer.apply_chat_template(
                payload["messages"],
                tokenize=True,
                add_generation_prompt=True,
                **payload.get("chat_template_kwargs", {}),
            )
        if isinstance(tokens, Mapping):
            tokens = tokens["input_ids"]
        if not isinstance(tokens, list) or not tokens or not isinstance(tokens[0], int):
            raise ValueError("Tokenizer did not return a flat token-ID sequence")
        output = payload["max_tokens"]
        if len(tokens) + output > max_model_len:
            raise ValueError(
                f"Context overflow: {len(tokens)} input + {output} output > {max_model_len}; "
                "conversation was not truncated"
            )
        return {
            "input_tokens": len(tokens),
            "max_output_tokens": output,
            "max_model_len": max_model_len,
        }

    return check


def _read_response(response: Any, started: float) -> tuple[dict[str, Any], dict[str, Any]]:
    headers_seconds = time.monotonic() - started
    content_type = response.headers.get("Content-Type", "")
    timings: dict[str, Any] = {
        "time_to_response_headers_seconds": headers_seconds,
        "time_to_first_content_seconds": None,
        "first_content_at_utc": None,
        "last_content_at_utc": None,
        "content_chunk_count": 0,
        "inter_content_chunk_seconds_mean": None,
        "inter_content_chunk_seconds_p95": None,
        "streamed": "text/event-stream" in content_type,
    }
    if not timings["streamed"]:
        value = json.loads(response.read().decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Chat response must be a JSON object")
        return value, timings
    chunks: list[str] = []
    reasoning: list[str] = []
    arrivals: list[float] = []
    value: dict[str, Any] = {}
    finish = None
    done = False
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        item = json.loads(data)
        if item.get("error"):
            raise ValueError("Provider returned an error in the chat stream")
        for key in ("id", "model", "created", "system_fingerprint", "usage"):
            if item.get(key) is not None:
                value[key] = item[key]
        for choice in item.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            content = delta.get("content")
            if isinstance(content, str) and content:
                now = time.monotonic()
                if not arrivals:
                    timings["time_to_first_content_seconds"] = now - started
                    timings["first_content_at_utc"] = utc_now()
                arrivals.append(now)
                timings["last_content_at_utc"] = utc_now()
                chunks.append(content)
            thought = delta.get("reasoning_content", delta.get("reasoning"))
            if isinstance(thought, str):
                reasoning.append(thought)
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    if not done or finish is None:
        raise ValueError("Chat stream ended before its completion marker")
    gaps = sorted(b - a for a, b in zip(arrivals, arrivals[1:]))
    timings.update(
        {
            "content_chunk_count": len(arrivals),
            "inter_content_chunk_seconds_mean": statistics.mean(gaps) if gaps else None,
            "inter_content_chunk_seconds_p95": gaps[int(0.95 * (len(gaps) - 1))] if gaps else None,
            "decode_content_seconds": arrivals[-1] - arrivals[0] if len(arrivals) > 1 else None,
        }
    )
    value["choices"] = [
        {
            "index": 0,
            "message": {"content": "".join(chunks), "reasoning_content": "".join(reasoning)},
            "finish_reason": finish,
        }
    ]
    return value, timings


def _request_chat_unlimited(
    url: str,
    *,
    payload: dict[str, Any],
    timeout: float,
    retries: int,
    api_key_env: str = "VLLM_API_KEY",
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Time each HTTP attempt independently of local executor/semaphore waiting."""
    validate_number(timeout, "timeout", minimum=0.001)
    if type(retries) is not int or retries < 0:
        raise ValueError("Retries must be a nonnegative integer")
    context = current_context() if context is None else context
    log: RequestLog | None = context.get("log")
    metadata = {key: value for key, value in context.items() if key != "log"}
    logical_id = metadata.get("operation_id", uuid.uuid4().hex)
    if log and log.request_guard and context.get("local"):
        metadata["context_preflight"] = log.request_guard(payload)
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    headers = {"Accept": "text/event-stream, application/json", "Content-Type": "application/json"}
    key = os.environ.get(api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    logical_started = time.monotonic()
    attempt_records = []
    for index in range(retries + 1):
        attempt_id = uuid.uuid4().hex
        headers["X-Request-Id"] = attempt_id
        if log:
            log.append(
                {
                    "event": "http_attempt_started",
                    **metadata,
                    "logical_request_id": logical_id,
                    "attempt_id": attempt_id,
                    "attempt_index": index + 1,
                    "endpoint": url,
                    "payload_sha256": stable_hash(payload),
                    "payload": payload,
                }
            )
            with log.lock:
                log.attempts += 1
        sent_utc = utc_now()
        sent = time.monotonic()
        response_data = None
        timings: dict[str, Any] = {}
        status = None
        server_request_id = None
        error = None
        retryable = False
        try:
            request = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
                server_request_id = response.headers.get("X-Request-Id")
                response_data, timings = _read_response(response, sent)
            finished = time.monotonic()
            usage = response_data.get("usage")
            if not isinstance(usage, dict) or not (
                {"prompt_tokens", "completion_tokens"} <= usage.keys()
                or {"input_tokens", "output_tokens"} <= usage.keys()
            ):
                raise ValueError("Chat response omitted token usage needed for full-run accounting")
            normalized = token_usage(usage)
            choices = response_data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Chat response has no completion")
            finish = choices[0].get("finish_reason")
            if finish == "error" or choices[0].get("error"):
                provider_error = choices[0].get("error") or {}
                code = provider_error.get("code") if isinstance(provider_error, dict) else None
                retryable = code in RETRYABLE_STATUS_CODES or (finish == "error" and code is None)
                raise ValueError(f"Provider completion failed: code={code}, finish_reason={finish}")
            if finish is None:
                raise ValueError("Chat response omitted its finish reason")
            if finish in {"length", "max_tokens", "content_filter"}:
                raise ValueError(f"Incomplete completion: finish_reason={finish}")
        except urllib.error.HTTPError as exc:
            finished = time.monotonic()
            status = exc.code
            retryable = exc.code in RETRYABLE_STATUS_CODES
            error = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            finished = time.monotonic()
            retryable = True
            error = type(exc).__name__
        except (ValueError, KeyError, TypeError) as exc:
            finished = time.monotonic()
            error = str(exc)
        record = {
            "attempt_id": attempt_id,
            "attempt_index": index + 1,
            "sent_at_utc": sent_utc,
            "finished_at_utc": utc_now(),
            "response_seconds": finished - sent,
            "http_status": status,
            "server_request_id": server_request_id,
            "status": "success" if error is None else "error",
            "error": error,
            "usage_raw": response_data.get("usage") if response_data else None,
            **timings,
        }
        attempt_records.append(record)
        if log:
            log.append(
                {
                    "event": "http_attempt_finished",
                    **metadata,
                    "logical_request_id": logical_id,
                    **record,
                    "response": response_data,
                }
            )
        if error is None:
            telemetry = {
                "logical_request_id": logical_id,
                "request_wall_seconds": time.monotonic() - logical_started,
                "response_seconds": record["response_seconds"],
                "attempt_count": len(attempt_records),
                "retry_count": len(attempt_records) - 1,
                "attempts": attempt_records,
                "usage_raw": response_data["usage"],
                "usage": normalized,
                "completion_tokens_per_response_second": (
                    normalized["output_tokens"] / record["response_seconds"]
                    if record["response_seconds"] > 0
                    else None
                ),
                **timings,
            }
            response_data["_telemetry"] = telemetry
            return response_data
        if not retryable or index == retries:
            raise ChatRequestError(error, attempt_records)
        backoff = min(2**index, 8)
        if log:
            log.append(
                {
                    "event": "retry_backoff",
                    **metadata,
                    "logical_request_id": logical_id,
                    "backoff_seconds": backoff,
                }
            )
        time.sleep(backoff)
    raise RuntimeError("Chat request failed")


def request_chat(url: str, *, context: dict[str, Any] | None = None, **kwargs) -> dict[str, Any]:
    """Share an endpoint cap across parallel model jobs; time its wait separately."""
    context = dict(current_context() if context is None else context)
    base_url = url.removesuffix("/chat/completions").rstrip("/")
    with _ENDPOINT_LOCK:
        semaphore = _ENDPOINT_LIMITS.get(base_url)
    queued = time.monotonic()
    if semaphore:
        semaphore.acquire()
    context["endpoint_queue_seconds"] = time.monotonic() - queued
    try:
        response = _request_chat_unlimited(url, context=context, **kwargs)
        response["_telemetry"]["endpoint_queue_seconds"] = context["endpoint_queue_seconds"]
        return response
    finally:
        if semaphore:
            semaphore.release()
