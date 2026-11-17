"""Run the frozen 64-case Qwen3-4B standard/EAGLE-3 performance pilot."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import os
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from soap_data.generation import PROMPT_TEMPLATES, PROMPT_VERSION, _select_prompt
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json
from soap_data.rq1 import _call_chat, _GpuSampler, _stable_seed
from soap_data.telemetry import (
    RequestLog,
    configure_endpoint_limit,
    request_context,
    server_metrics_snapshot,
    tokenizer_guard,
    utc_now,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT_REVISION = "fd331e59626c8e95c392381a16ee59d518727fbb"
DRAFT_PATH = (
    "/data2/faizanf/hf/hub/models--AngelSlim--Qwen3-4B_eagle3/snapshots/"
    "fd331e59626c8e95c392381a16ee59d518727fbb"
)
PILOT_CONFIG = ROOT / "configs/performance_pilot_v1.json"
PILOT_INPUTS = ROOT / "data/processed/performance_pilot_v1/evaluation_inputs.jsonl"
PILOT_METADATA = ROOT / "data/processed/performance_pilot_v1/metadata.jsonl"
TOKENIZER_PATH = Path(
    "/data2/faizanf/hf/hub/models--Qwen--Qwen3-4B/snapshots/"
    "1cfa9a7208912126459214e8b04321603b3df60c"
)
VLLM = Path("/home/faizanf/miniconda3/envs/monofacts/bin/vllm")
MAX_MODEL_LEN = 32768
MAX_TOKENS = 4096
TEMPERATURE = 0.8
BASE_SEED = 282
CONCURRENCY = 64
GPU_MEMORY_UTILIZATION = 0.90
SCHEDULER_BUDGETS = (2048, 8192, 16384)


class Progress:
    def __init__(self, output: Path):
        self.path = output / "progress.jsonl"
        self.lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> None:
        row = {"at_utc": utc_now(), "event": event, **fields}
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def configurations(*, include_extensions: bool = False) -> list[dict[str, Any]]:
    """Interleave methods in wave one so both EAGLE draft depths are exercised first."""
    by_key = {
        (method, budget): {
            "name": f"{method}_b{budget}",
            "method": method,
            "max_num_batched_tokens": budget,
            "speculative_tokens": {"eagle3_k2": 2, "eagle3_k4": 4}.get(method),
        }
        for method in ("standard", "eagle3_k2", "eagle3_k4")
        for budget in SCHEDULER_BUDGETS
    }
    order = [
        ("standard", 2048),
        ("eagle3_k2", 2048),
        ("eagle3_k4", 2048),
        ("standard", 8192),
        ("standard", 16384),
        ("eagle3_k2", 8192),
        ("eagle3_k4", 8192),
        ("eagle3_k2", 16384),
        ("eagle3_k4", 16384),
    ]
    configs = [by_key[key] for key in order]
    if include_extensions:
        configs.extend(
            {
                "name": f"eagle3_k{k}_b2048",
                "method": f"eagle3_k{k}",
                "max_num_batched_tokens": 2048,
                "speculative_tokens": k,
            }
            for k in (1, 3, 5)
        )
    return configs


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_and_load_pilot() -> tuple[
    list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]
]:
    manifest = read_json(PILOT_CONFIG)
    if stable_hash(PROMPT_TEMPLATES) != manifest["prompt_sha256"]:
        raise ValueError("Current generation prompt templates differ from the frozen pilot")
    expected_hashes = manifest["artifact_sha256"]
    if sha256_file(PILOT_INPUTS) != expected_hashes["evaluation_inputs.jsonl"]:
        raise ValueError("Frozen pilot input checksum does not match its manifest")
    if sha256_file(PILOT_METADATA) != expected_hashes["metadata.jsonl"]:
        raise ValueError("Frozen pilot metadata checksum does not match its manifest")
    inputs = read_jsonl(PILOT_INPUTS)
    metadata_rows = read_jsonl(PILOT_METADATA)
    if len(inputs) != 64 or len(metadata_rows) != 64:
        raise ValueError(
            "The frozen performance pilot must contain exactly 64 inputs and metadata rows"
        )
    if len({row["example_id"] for row in inputs}) != 64:
        raise ValueError("Frozen pilot example IDs are not unique")
    metadata = {row["example_id"]: row for row in metadata_rows}
    if set(metadata) != {row["example_id"] for row in inputs}:
        raise ValueError("Frozen pilot inputs and metadata have different ID membership")
    if not TOKENIZER_PATH.is_dir():
        raise FileNotFoundError(f"Pinned local Qwen tokenizer is missing: {TOKENIZER_PATH}")
    return inputs, metadata, manifest


def request_messages(row: dict[str, Any], metadata: dict[str, Any]) -> list[dict[str, str]]:
    source = metadata["source"]
    _, prompt = _select_prompt(source["dataset"], source["dataset_metadata"].get("subset"))
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": "Write the clinical note in the reference style requested above "
            "from this conversation:\n\n" + row["conversation"]["raw_text"],
        },
    ]


def attach_generation_metadata(
    result: dict[str, Any],
    row: dict[str, Any],
    metadata: dict[str, Any],
    configuration: str,
    stage: str,
) -> dict[str, Any]:
    """Attach frozen input metadata to a completed or preflight generation result."""
    if metadata["example_id"] != row["example_id"]:
        raise ValueError("Generation result metadata does not match its input example ID")
    result.update(
        {
            "example_id": row["example_id"],
            "dataset": metadata["source"]["dataset"],
            "configuration": configuration,
            "stage": stage,
            "seed": _stable_seed(BASE_SEED, row["example_id"], "qwen4_spec_performance_pilot"),
        }
    )
    return result


def check_local_server(
    base_url: str, process: subprocess.Popen, timeout: float = 1800
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_error: str | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"vLLM exited with status {process.returncode}; inspect the config server.log"
            )
        try:
            with urllib.request.urlopen(base_url + "/models", timeout=5) as response:
                models = json.load(response)
            entries = models.get("data", [])
            if entries and entries[0].get("id") == MODEL:
                if entries[0].get("max_model_len") != MAX_MODEL_LEN:
                    raise ValueError("vLLM model context differs from the requested 32,768 tokens")
                return models
            last_error = f"Unexpected served model listing: {entries!r}"
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(5)
    raise TimeoutError(f"vLLM endpoint did not become ready within {timeout}s: {last_error}")


def start_server(
    config: dict[str, Any], gpu: int, port: int, output: Path
) -> tuple[subprocess.Popen, Any, str, list[str]]:
    server_log = (output / config["name"] / "server.log").open("a", encoding="utf-8")
    base_url = f"http://127.0.0.1:{port}/v1"
    args = [
        str(VLLM),
        "serve",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--revision",
        MODEL_REVISION,
        "--tokenizer-revision",
        MODEL_REVISION,
        "--download-dir",
        "/data2/faizanf/vllm-models",
        "--dtype",
        "bfloat16",
        "--generation-config",
        "vllm",
        "--enable-request-id-headers",
        "--enable-prompt-tokens-details",
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(CONCURRENCY),
        "--max-num-batched-tokens",
        str(config["max_num_batched_tokens"]),
        "--async-scheduling",
        "--reasoning-parser",
        "qwen3",
    ]
    if config["speculative_tokens"] is not None:
        speculative = {
            "method": "eagle3",
            "model": DRAFT_PATH,
            "num_speculative_tokens": config["speculative_tokens"],
            "draft_tensor_parallel_size": 1,
        }
        args.extend(["--speculative-config", json.dumps(speculative, separators=(",", ":"))])
    env = os.environ.copy()
    env.pop("HF_HUB_OFFLINE", None)
    env.update(
        {
            "PATH": f"/home/faizanf/miniconda3/envs/monofacts/bin:{env.get('PATH', '')}",
            "HF_HOME": "/data2/faizanf/hf",
            "HF_HUB_CACHE": "/data2/faizanf/hf/hub",
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "FLASHINFER_WORKSPACE_BASE": "/data2/faizanf/flashinfer_workspace",
        }
    )
    process = subprocess.Popen(
        args,
        cwd=ROOT,
        env=env,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, server_log, base_url, args


def stop_servers(servers: list[dict[str, Any]]) -> None:
    for server in servers:
        process = server["process"]
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 30
    for server in servers:
        process = server["process"]
        remaining = max(0.1, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        server["server_log"].close()


def run_request(
    *,
    row: dict[str, Any],
    metadata: dict[str, Any],
    config: dict[str, Any],
    endpoint: str,
    log: RequestLog,
    barrier: threading.Barrier | None,
    stage: str,
) -> dict[str, Any]:
    example_id = row["example_id"]
    op_id = log.operation_id(stage, example_id)
    cached = log.cached(op_id)
    if cached is not None:
        return cached
    messages = request_messages(row, metadata)
    if barrier:
        barrier.wait(timeout=300)
    context = {
        "log": log,
        "operation_id": op_id,
        "stage": stage,
        "example_id": example_id,
        "local": True,
    }
    with request_context(context):
        result = _call_chat(
            base_url=endpoint,
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            seed=_stable_seed(BASE_SEED, example_id, "qwen4_spec_performance_pilot"),
            timeout=900,
            api_key_env="VLLM_API_KEY",
            local=True,
        )
    if not result["text"].strip():
        raise ValueError(f"Empty completion for {example_id} ({config['name']}, {stage})")
    attach_generation_metadata(result, row, metadata, configuration=config["name"], stage=stage)
    log.complete(op_id, result)
    return result


def prom_counters(text: str) -> dict[str, float]:
    sums: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith("vllm:spec_decode_"):
            continue
        name, _, value = line.rpartition(" ")
        if name.endswith("_created"):
            continue
        try:
            sums[name.split("{", 1)[0]] = sums.get(name.split("{", 1)[0], 0.0) + float(value)
        except ValueError:
            continue
    return sums


def write_metrics(base_url: str, path: Path) -> dict[str, float]:
    url = base_url.removesuffix("/v1") + "/metrics"
    with urllib.request.urlopen(url, timeout=10) as response:
        text = response.read().decode("utf-8")
    if "vllm:" not in text:
        raise ValueError(f"vLLM metrics endpoint returned no Prometheus metrics: {url}")
    path.write_text(text, encoding="utf-8")
    return prom_counters(text)


def run_configuration(
    config: dict[str, Any],
    gpu: int,
    server: dict[str, Any],
    prepared: list[dict[str, Any]],
    output: Path,
    progress: Progress,
    sampler_interval: float,
) -> dict[str, Any]:
    config_dir = output / config["name"]
    base_url = server["base_url"]
    run_configuration = {
        "purpose": "Qwen3-4B performance pilot on the frozen 64-case subset",
        "configuration": config,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "draft_model": "AngelSlim/Qwen3-4B_eagle3"
        if config["speculative_tokens"] is not None
        else None,
        "draft_revision": DRAFT_REVISION if config["speculative_tokens"] is not None else None,
        "gpu_index": server["gpu"],
        "generator_base_url": base_url,
        "input_count": len(prepared),
        "max_num_seqs": CONCURRENCY,
        "parallel_requests_per_gpu": CONCURRENCY,
        "max_model_len": MAX_MODEL_LEN,
        "max_tokens": MAX_TOKENS,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "temperature": TEMPERATURE,
        "thinking": False,
        "dtype": "bfloat16",
        "generation_prompt_version": PROMPT_VERSION,
        "pilot_manifest_sha256": sha256_file(PILOT_CONFIG),
        "pilot_inputs_sha256": sha256_file(PILOT_INPUTS),
        "pilot_metadata_sha256": sha256_file(PILOT_METADATA),
        "authorization": (
            "User authorized running the Qwen4B speculative pilot on the frozen 64-case subset."
        ),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    write_json(config_dir / "configuration.json", run_configuration)
    log = RequestLog(config_dir / "requests.jsonl", run_configuration)
    configure_endpoint_limit(base_url, CONCURRENCY)
    guard = prepared[0]["guard"]
    log.request_guard = guard
    server_metrics_snapshot(log, config["name"], "server_ready")

    progress.emit(
        "configuration_requests_started",
        configuration=config["name"],
        gpu_index=gpu,
        base_url=base_url,
        requested=CONCURRENCY,
    )
    warmup = run_request(
        row=prepared[0]["input"],
        metadata=prepared[0]["metadata"],
        config=config,
        endpoint=base_url,
        log=log,
        barrier=None,
        stage="warmup",
    )
    if warmup["finish_reason"] not in {"stop", "length"}:
        raise ValueError(f"Unexpected warm-up finish reason: {warmup['finish_reason']}")
    progress.emit(
        "warmup_completed",
        configuration=config["name"],
        finish_reason=warmup["finish_reason"],
        output_tokens=warmup["usage"]["output_tokens"],
    )

    before = write_metrics(base_url, config_dir / "metrics_before.prom")
    sampler = _GpuSampler(gpu, interval=sampler_interval)
    sampler.start()
    started = time.monotonic()
    barrier = threading.Barrier(CONCURRENCY)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    active = 0
    max_active = 0
    active_lock = threading.Lock()

    def task(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, max_active
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            return run_request(
                row=item["input"],
                metadata=item["metadata"],
                config=config,
                endpoint=base_url,
                log=log,
                barrier=barrier,
                stage="measured_generation",
            )
        finally:
            with active_lock:
                active -= 1

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=CONCURRENCY, thread_name_prefix=f"{config['name']}-request"
    ) as executor:
        futures = {executor.submit(task, item): item["input"]["example_id"] for item in prepared}
        for future in concurrent.futures.as_completed(futures):
            example_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                progress.emit(
                    "request_completed",
                    configuration=config["name"],
                    example_id=example_id,
                    finish_reason=result["finish_reason"],
                    input_tokens=result["usage"]["input_tokens"],
                    output_tokens=result["usage"]["output_tokens"],
                    latency_seconds=result["latency_seconds"],
                )
            except Exception as exc:  # Keep other requests running and log every failure.
                errors.append({"example_id": example_id, "error": f"{type(exc).__name__}: {exc}"})
                log.append(
                    {
                        "event": "operation_failed",
                        "stage": "measured_generation",
                        "example_id": example_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                progress.emit(
                    "request_failed",
                    configuration=config["name"],
                    example_id=example_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
    elapsed = time.monotonic() - started
    gpu = sampler.stop()
    after = write_metrics(base_url, config_dir / "metrics_after.prom")
    server_metrics_snapshot(log, config["name"], "measurement_complete")
    counter_delta = {
        key: after.get(key, 0.0) - before.get(key, 0.0)
        for key in sorted(before.keys() | after.keys())
    }
    successful = len(results)
    reasons: dict[str, int] = {}
    for result in results:
        reasons[result["finish_reason"]] = reasons.get(result["finish_reason"], 0) + 1
    latencies = sorted(result["latency_seconds"] for result in results)
    first_token_latencies = sorted(
        result["telemetry"]["time_to_first_content_seconds"]
        for result in results
        if result["telemetry"].get("time_to_first_content_seconds") is not None
    )
    gpu_active = gpu.get("gpu_active_seconds")
    summary = {
        "configuration": config,
        "status": "completed" if successful == CONCURRENCY and not errors else "failed",
        "gpu_index": server["gpu"],
        "server_models": server["models"],
        "measured_request_count": successful,
        "target_request_count": CONCURRENCY,
        "warmup_request_count": 1,
        "max_client_in_flight": max_active,
        "batch_wall_seconds": elapsed,
        "requests_per_second": successful / elapsed if elapsed else None,
        "input_tokens": sum(result["usage"]["input_tokens"] for result in results),
        "output_tokens": sum(result["usage"]["output_tokens"] for result in results),
        "generated_tokens_per_second_wall": (
            sum(result["usage"]["output_tokens"] for result in results) / elapsed
            if elapsed
            else None
        ),
        "per_request_latency_seconds": {
            "n": len(latencies),
            "p50": statistics.median(latencies) if latencies else None,
            "p95": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "per_request_time_to_first_content_seconds": {
            "n": len(first_token_latencies),
            "p50": statistics.median(first_token_latencies) if first_token_latencies else None,
            "p95": (
                first_token_latencies[int(0.95 * (len(first_token_latencies) - 1))]
                if first_token_latencies
                else None
            ),
        },
        "finish_reason_counts": reasons,
        "output_cap_reached_count": reasons.get("length", 0),
        "gpu_measurement": gpu,
        "gpu_active_seconds_total": gpu_active,
        "allocated_gpu_seconds_by_note": "Not allocated; requests overlap at concurrency 64.",
        "speculative_metrics_before": before,
        "speculative_metrics_after": after,
        "speculative_metrics_delta": counter_delta,
        "speculative_acceptance_rate": (
            counter_delta.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            / counter_delta["vllm:spec_decode_num_draft_tokens_total"]
            if counter_delta.get("vllm:spec_decode_num_draft_tokens_total", 0.0) > 0
            else None
        ),
        "errors": errors,
        "request_log_summary": log.summary(),
        "notes_path": str(config_dir / "notes.jsonl"),
        "requests_path": str(config_dir / "requests.jsonl"),
    }
    note_path = config_dir / "notes.jsonl"
    for result in sorted(results, key=lambda row: row["example_id"]):
        append_jsonl(
            note_path,
            {
                "example_id": result["example_id"],
                "dataset": result["dataset"],
                "configuration": result["configuration"],
                "stage": result["stage"],
                "note": result["text"],
                "finish_reason": result["finish_reason"],
                "usage": result["usage"],
                "latency_seconds": result["latency_seconds"],
                "telemetry": result["telemetry"],
                "seed": result["seed"],
            },
        )
    write_json(config_dir / "summary.json", summary)
    log.close()
    if errors or successful != CONCURRENCY:
        raise RuntimeError(
            f"{config['name']} completed {successful}/{CONCURRENCY} measured requests "
            f"with {len(errors)} errors; inspect {config_dir}"
        )
    progress.emit(
        "configuration_completed",
        configuration=config["name"],
        gpu_index=server["gpu"],
        measured_request_count=successful,
        batch_wall_seconds=elapsed,
        output_cap_reached_count=summary["output_cap_reached_count"],
        spec_decode_draft_tokens=counter_delta.get("vllm:spec_decode_num_draft_tokens_total"),
        spec_decode_accepted_tokens=counter_delta.get("vllm:spec_decode_num_accepted_tokens_total"),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/runs/qwen4_spec_pilot_v1")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--gpu-sample-interval", type=float, default=1.0)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=[config["name"] for config in configurations(include_extensions=True)],
        help="Run only these configurations; defaults to the original nine-config matrix.",
    )
    parser.add_argument(
        "--startup-only",
        choices=[config["name"] for config in configurations(include_extensions=True)],
        help="Load a configuration and wait for /models, then stop without sending requests.",
    )
    args = parser.parse_args()
    if not 1 <= len(args.gpus) <= 4 or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("Specify one to four distinct physical GPUs")
    if any(gpu < 0 for gpu in args.gpus):
        raise ValueError("GPU indices must be nonnegative")
    if args.gpu_sample_interval < 0.1:
        raise ValueError("GPU sampling interval must be at least 0.1 seconds")
    if not VLLM.is_file() or not Path(DRAFT_PATH).is_dir():
        raise FileNotFoundError(
            "Pinned vLLM executable or Qwen EAGLE-3 draft checkpoint is missing"
        )
    inputs, metadata, pilot_manifest = validate_and_load_pilot()
    guard = tokenizer_guard(TOKENIZER_PATH, MAX_MODEL_LEN)
    prepared: list[dict[str, Any]] = []
    for row in inputs:
        example_id = row["example_id"]
        messages = request_messages(row, metadata[example_id])
        prompt_tokens = guard(
            {
                "messages": messages,
                "max_tokens": MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        expected = next(
            item["prompt_tokens"]
            for item in pilot_manifest["selected"]
            if item["example_id"] == example_id
        )
        if prompt_tokens["input_tokens"] != expected:
            raise ValueError(
                f"Prompt token drift for {example_id}: manifest {expected}, actual "
                f"{prompt_tokens['input_tokens']}"
            )
        prepared.append(
            {
                "input": row,
                "metadata": metadata[example_id],
                "prompt_tokens": prompt_tokens,
                "guard": guard,
            }
        )
    configs = configurations()
    if args.configurations:
        if len(set(args.configurations)) != len(args.configurations):
            raise ValueError("Configuration selection must not contain duplicates")
        available = {config["name"]: config for config in configurations(include_extensions=True)}
        configs = [available[name] for name in args.configurations]
    if args.startup_only:
        configs = [
            config
            for config in configurations(include_extensions=True)
            if config["name"] == args.startup_only
        ]
    for item in prepared:
        probe = attach_generation_metadata(
            {"text": "preflight"},
            item["input"],
            item["metadata"],
            configuration="preflight",
            stage="preflight",
        )
        if probe["dataset"] != item["metadata"]["source"]["dataset"]:
            raise ValueError(f"Dataset metadata preflight failed for {item['input']['example_id']}")
    if args.plan_only:
        print(
            json.dumps(
                {
                    "pilot_count": len(prepared),
                    "dataset_counts": pilot_manifest["counts"],
                    "configuration_count": len(configs),
                    "measured_request_count": len(configs) * len(prepared),
                    "warmup_request_count": len(configs),
                    "max_gpus": len(args.gpus),
                    "parallel_requests_per_gpu": CONCURRENCY,
                    "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                    "configurations": configs,
                    "token_preflight": "all prompt lengths matched frozen manifest",
                },
                indent=2,
            )
        )
        return

    if args.startup_only:
        if len(args.gpus) != 1:
            raise ValueError("A no-request startup probe uses exactly one GPU")
        config = next(config for config in configs if config["name"] == args.startup_only)
        probe_root = Path("/tmp") / f"qwen4_spec_startup_probe_{time.time_ns()}"
        (probe_root / config["name"]).mkdir(parents=True, exist_ok=True)
        gpu = args.gpus[0]
        port = 18100 + gpu
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        process, server_log, base_url, command = start_server(config, gpu, port, probe_root)
        server = {"process": process, "server_log": server_log}
        try:
            models = check_local_server(base_url, process, timeout=args.startup_timeout)
            write_json(
                probe_root / "startup_probe.json",
                {
                    "status": "ready",
                    "configuration": config,
                    "gpu_index": gpu,
                    "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                    "model": models["data"][0]["id"],
                    "max_model_len": models["data"][0]["max_model_len"],
                    "request_count": 0,
                    "server_command": command,
                },
            )
            print(f"Startup probe passed: {json.dumps(config)}; artifacts: {probe_root}")
        finally:
            stop_servers([server])
        return

    output = args.output_dir.resolve()
    existing_artifacts = (
        [path for path in output.iterdir() if path.name != "supervisor.log"]
        if output.exists()
        else []
    )
    if existing_artifacts:
        raise FileExistsError(f"Refusing to overwrite nonempty pilot output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    progress = Progress(output)
    started_at = utc_now()
    code_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in [
            Path(__file__),
            ROOT / "src/soap_data/generation.py",
            ROOT / "src/soap_data/rq1.py",
        ]
    }
    manifest = {
        "study": "Qwen3-4B performance-only standard versus EAGLE-3 pilot",
        "status": "running",
        "started_at_utc": started_at,
        "pilot_manifest_sha256": sha256_file(PILOT_CONFIG),
        "pilot_inputs_sha256": sha256_file(PILOT_INPUTS),
        "pilot_metadata_sha256": sha256_file(PILOT_METADATA),
        "pilot_version": pilot_manifest["pilot_version"],
        "pilot_size": len(prepared),
        "dataset_counts": pilot_manifest["counts"],
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "draft_model": "AngelSlim/Qwen3-4B_eagle3",
        "draft_revision": DRAFT_REVISION,
        "max_model_len": MAX_MODEL_LEN,
        "max_tokens": MAX_TOKENS,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "temperature": TEMPERATURE,
        "thinking": False,
        "parallel_requests_per_gpu": CONCURRENCY,
        "gpus": args.gpus,
        "configuration_count": len(configs),
        "measured_request_count": len(configs) * len(prepared),
        "warmup_request_count": len(configs),
        "configurations": configs,
        "code_sha256": code_hashes,
        "prompt_template_sha256": stable_hash(PROMPT_TEMPLATES),
        "vllm_version": importlib.metadata.version("vllm"),
        "hardware": subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip(),
        "prompt_token_preflight": (
            "All 64 prompts match the frozen Qwen tokenizer manifest and fit the context "
            "with the 4096-token output reservation."
        ),
        "limitations": [
            "Performance pilot only; the subset is not used for prompt, judge, or quality tuning.",
            "GPU active seconds are device-level utilization integrals over each measured batch, "
            "not per-request measurements.",
            "The 64 concurrent requests cover the frozen prompt-length distribution, not 64 "
            "full-context requests.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    progress.emit("pilot_started", output_dir=str(output), configurations=len(configs))
    all_summaries = []
    run_status = "failed"
    current_config = None
    try:
        # Rotate GPU assignment across waves to avoid tying a method to one physical card.
        for wave_start in range(0, len(configs), len(args.gpus)):
            wave = configs[wave_start : wave_start + len(args.gpus)]
            servers: list[dict[str, Any]] = []
            try:
                for offset, config in enumerate(wave):
                    current_config = config["name"]
                    gpu = args.gpus[(offset + wave_start // len(args.gpus)) % len(args.gpus)]
                    port = 18100 + gpu
                    with socket.socket() as probe:
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        probe.bind(("127.0.0.1", port))
                    config_dir = output / config["name"]
                    config_dir.mkdir(parents=True, exist_ok=True)
                    progress.emit(
                        "server_starting",
                        configuration=config["name"],
                        gpu_index=gpu,
                        port=port,
                        batch_token_budget=config["max_num_batched_tokens"],
                        speculative_tokens=config["speculative_tokens"],
                    )
                    process, server_log, base_url, command = start_server(config, gpu, port, output)
                    servers.append(
                        {
                            "config": config,
                            "gpu": gpu,
                            "port": port,
                            "process": process,
                            "server_log": server_log,
                            "base_url": base_url,
                            "command": command,
                        }
                    )
                    time.sleep(10)
                for server in servers:
                    config = server["config"]
                    listing = check_local_server(
                        server["base_url"], server["process"], timeout=args.startup_timeout
                    )
                    server["models"] = listing
                    progress.emit(
                        "server_ready",
                        configuration=config["name"],
                        gpu_index=server["gpu"],
                        model=listing["data"][0]["id"],
                        max_model_len=listing["data"][0]["max_model_len"],
                    )
                wave_summaries = []
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(servers), thread_name_prefix="qwen4-spec-config"
                ) as executor:
                    futures = {
                        executor.submit(
                            run_configuration,
                            server["config"],
                            server["gpu"],
                            server,
                            prepared,
                            output,
                            progress,
                            args.gpu_sample_interval,
                        ): server["config"]["name"]
                        for server in servers
                    }
                    for future in concurrent.futures.as_completed(futures):
                        current_config = futures[future]
                        wave_summaries.append(future.result())
                all_summaries.extend(wave_summaries)
            finally:
                stop_servers(servers)
                progress.emit(
                    "wave_servers_stopped",
                    configurations=[server["config"]["name"] for server in servers],
                )
        run_status = "completed"
    except Exception as exc:
        progress.emit(
            "pilot_failed",
            configuration=current_config,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        manifest.update(
            {
                "status": run_status,
                "finished_at_utc": utc_now(),
                "completed_configurations": len(all_summaries),
                "summaries": all_summaries,
            }
        )
        write_json(output / "manifest.json", manifest)
    progress.emit("pilot_completed", status=run_status, configurations=len(all_summaries))


if __name__ == "__main__":
    main()
