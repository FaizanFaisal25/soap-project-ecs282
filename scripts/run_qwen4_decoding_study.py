"""Run the paired full-cohort Qwen3-4B decoding experiment."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import subprocess
import time
import traceback

from run_qwen4_spec_pilot import (
    CONCURRENCY,
    DRAFT_REVISION,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    MODEL,
    MODEL_REVISION,
    ROOT,
    TEMPERATURE,
    TOKENIZER_PATH,
    check_local_server,
    configurations,
    prom_counters,
    run_request,
    start_server,
    stop_servers,
    write_metrics,
)

from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json
from soap_data.providers import load_api_keys
from soap_data.rq1 import run_rq1
from soap_data.telemetry import RequestLog, configure_endpoint_limit, utc_now

OUT = ROOT / "data/runs/qwen4_decoding_study_c16_v1"
BASELINE = ROOT / "data/runs/qwen4_decoding_study_v1"
PROCESSED = ROOT / "data/processed/v1"
INPUTS = PROCESSED / "evaluation_inputs.jsonl"
METADATA = PROCESSED / "metadata.jsonl"
AUX_URL = "https://api.openai.com/v1"
OUTPUT_CAP_RETRIES = 3
MODES = ("eagle3", "standard")
CONFIGS = {c["name"]: c for c in configurations(include_extensions=True)}


def stage(name, **details):
    print(utc_now(), name, details, flush=True)
    write_json(OUT / "progress.json", {"stage": name, "at_utc": utc_now(), **details})


def run_mode(mode, config, gpu, study):
    folder = OUT / mode
    folder.mkdir(exist_ok=True)
    output = folder / "notes.jsonl"
    journal = folder / "requests.jsonl"
    note_manifest = output.with_suffix(".jsonl.manifest.json")
    if note_manifest.exists():
        previous = read_json(note_manifest)
        if previous["output_note_count"] != 1820 or previous["output_sha256"] != sha256_file(
            output
        ):
            raise ValueError(f"Invalid saved output for {mode}")
        if not (folder / "performance.json").exists():
            summarize_performance(folder, mode, config)
        return

    stage("server startup", mode=mode, gpu=gpu)
    (OUT / config["name"]).mkdir(exist_ok=True)
    server, log, endpoint, command = start_server(config, gpu, 18100 + gpu, OUT)
    try:
        models = check_local_server(endpoint, server)
        write_json(
            folder / "serving.json",
            {
                "configuration": config,
                "gpu": gpu,
                "command": command,
                "models": models,
                "study_sha256": stable_hash(study),
            },
        )
        configure_endpoint_limit(endpoint, CONCURRENCY)
        if not journal.exists():
            row = read_jsonl(ROOT / "data/processed/performance_pilot_v1/evaluation_inputs.jsonl")[
                0
            ]
            metadata = next(
                item for item in read_jsonl(METADATA) if item["example_id"] == row["example_id"]
            )
            warmup_path = folder / "warmup.jsonl"
            warmup = RequestLog(warmup_path, {"serving": command}, resume=warmup_path.exists())
            try:
                warm = run_request(
                    row=row,
                    metadata=metadata,
                    config=config,
                    endpoint=endpoint,
                    log=warmup,
                    barrier=None,
                    stage="warmup",
                )
                if warm["finish_reason"] != "stop":
                    raise RuntimeError(f"Warm-up did not stop normally for {mode}")
            finally:
                warmup.close()
        stage("full generation", mode=mode, gpu=gpu)
        for attempt in range(4):
            try:
                result = run_rq1(
                    project_root=ROOT,
                    input_path=INPUTS,
                    metadata_path=METADATA,
                    output_path=output,
                    model=MODEL,
                    base_url=endpoint,
                    auxiliary_base_url=AUX_URL,
                    auxiliary_model="gpt-6-luna",
                    auxiliary_api_key_env="OPENAI_API_KEY",
                    allow_external=True,
                    gpu_index=gpu,
                    partition="evaluation",
                    concurrency=CONCURRENCY,
                    hosted_auxiliary_concurrency=study["hosted_auxiliary_concurrency"],
                    max_tokens=MAX_TOKENS,
                    local_output_cap_retries=OUTPUT_CAP_RETRIES,
                    temperature=TEMPERATURE,
                    timeout=600,
                    auxiliary_input_usd_per_million=0.10,
                    auxiliary_output_usd_per_million=0.50,
                    request_log_path=journal,
                    resume=journal.exists(),
                    serving_fingerprint=stable_hash([study, config]),
                    model_revision=MODEL_REVISION,
                    tokenizer_path=TOKENIZER_PATH,
                    max_model_len=MAX_MODEL_LEN,
                )
                break
            except (RuntimeError, TimeoutError, ValueError) as exc:
                if attempt == 3 or server.poll() is not None or not journal.exists():
                    raise
                if "finish_reason=length" in str(exc):
                    raise
                stage("generation retry", mode=mode, retry=attempt + 1, error=str(exc))
                time.sleep(30)
        if result["output_note_count"] != 1820:
            raise ValueError(f"Incomplete final notes for {mode}")
        write_metrics(endpoint, folder / "metrics_final.prom")
        summarize_performance(folder, mode, config)
    finally:
        stop_servers([{"process": server, "server_log": log}])


def summarize_performance(folder, mode, config):
    stages = {}
    snapshots = {}
    for event in read_jsonl(folder / "requests.jsonl"):
        name = event.get("stage")
        if (
            event["event"] == "stage_finished"
            and event["new_request_count"]
            and event["gpu"]["samples"]
        ):
            stages.setdefault(name, []).append(event)
        if event["event"] == "server_metrics_snapshot" and event["status"] == "captured":
            snapshots.setdefault(name, []).append(
                (event["position"], prom_counters(event["prometheus_text"]))
            )
    output = {}
    for name, measured in stages.items():
        metrics = {}
        before = None
        for position, counters in snapshots.get(name, []):
            if position == "before":
                before = counters
            elif before is not None:
                for key, value in counters.items():
                    delta = value - before.get(key, 0)
                    if delta >= 0:
                        metrics[key] = metrics.get(key, 0) + delta
                before = None
        elapsed = sum(x["elapsed_seconds"] for x in measured)
        count = sum(x["new_request_count"] for x in measured)
        active = [x["gpu"]["gpu_active_seconds"] for x in measured]
        proposed = metrics.get("vllm:spec_decode_num_draft_tokens_total", 0)
        accepted = metrics.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        output[name] = {
            "requests": count,
            "wall_seconds": elapsed,
            "requests_per_second": count / elapsed,
            "output_tokens": sum(x["new_output_tokens"] for x in measured),
            "gpu_active_seconds": sum(active) if None not in active else None,
            "peak_memory_mib": max(x["gpu"]["peak_memory_mib"] for x in measured),
            "draft_tokens": proposed,
            "accepted_tokens": accepted,
            "acceptance_rate": accepted / proposed if proposed else None,
        }
    if set(output) != {
        "shared_first_draft",
        "best_of_n_shared_candidate_pool_max8",
        "refinement_revision",
    }:
        raise ValueError(f"Missing measured local stages for {mode}: {sorted(output)}")
    if mode == "eagle3" and any(row["accepted_tokens"] <= 0 for row in output.values()):
        raise ValueError("EAGLE did not record accepted tokens for every local stage")
    write_json(folder / "performance.json", {"mode": mode, "serving": config, "stages": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    baseline_path = BASELINE / "plan.json"
    baseline = read_json(baseline_path)
    selection = baseline["selection"]
    configs = {
        "eagle3": CONFIGS[f"eagle3_k{selection['depth']}_b2048"],
        "standard": CONFIGS["standard_b2048"],
    }
    study = {
        "selection": selection,
        "configs": configs,
        "mode_order": list(MODES),
        "gpu": args.gpu,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "context": MAX_MODEL_LEN,
        "output_cap": MAX_TOKENS,
        "output_cap_retry_policy": {
            "max_additional_attempts": OUTPUT_CAP_RETRIES,
            "trigger": "local output truncation",
            "seed": "deterministic alternate seed at the same token cap",
        },
        "temperature": TEMPERATURE,
        "concurrency": CONCURRENCY,
        "hosted_auxiliary_concurrency": baseline["concurrency"],
        "baseline_plan_sha256": sha256_file(baseline_path),
        "model_revision": MODEL_REVISION,
        "draft_revision": DRAFT_REVISION,
        "vllm_version": importlib.metadata.version("vllm"),
        "inputs_sha256": sha256_file(INPUTS),
        "metadata_sha256": sha256_file(METADATA),
        "methods": ["direct", "refinement", "best_of_n_n2", "best_of_n_n4", "best_of_n_n8"],
    }
    mismatches = [key for key in baseline if key != "concurrency" and study[key] != baseline[key]]
    if mismatches:
        raise ValueError(f"Settings differ from the full concurrency-64 comparison: {mismatches}")
    gpu_query = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    )
    gpu_uuid, driver_version = (part.strip() for part in gpu_query.strip().split(","))
    pilot = read_json(ROOT / "data/runs/qwen4_spec_pilot_v1/manifest.json")
    archived_gpu = next(
        line.split(", ")
        for line in pilot["hardware"].splitlines()
        if line.split(",", 1)[0] == str(args.gpu)
    )
    if [gpu_uuid, driver_version] != [archived_gpu[1], archived_gpu[4]]:
        raise ValueError("The GPU UUID or driver differs from the archived setup")
    study.update(gpu_uuid=gpu_uuid, gpu_driver_version=driver_version)
    if args.plan_only:
        print(study)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    plan = OUT / "plan.json"
    if plan.exists() and stable_hash(read_json(plan)) != stable_hash(study):
        raise ValueError("Frozen decoding study settings changed")
    write_json(plan, study)
    load_api_keys(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required for the authorized GPT-6 Luna stages")
    configure_endpoint_limit(AUX_URL, study["hosted_auxiliary_concurrency"])
    try:
        for mode in MODES:
            run_mode(mode, configs[mode], args.gpu, study)
        stage("generation complete")
    except Exception as exc:
        stage("generation failed", error=str(exc))
        traceback.print_exc()
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
