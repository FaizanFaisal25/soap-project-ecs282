"""Recover direct-note GPU estimates from complete original request journals.

Recovery performs no inference and leaves the original artifacts untouched. Hardware
wall time includes retries, but excludes idle time between separate run stages.
"""

from __future__ import annotations

import argparse
import copy
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from .telemetry import utc_now


def recover_direct_gpu(*, source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError("Recovery output must be a new directory")
    note_path = source / "notes.jsonl"
    journal_path = source / "requests.jsonl"
    manifest_path = source / "notes.jsonl.manifest.json"
    manifest = read_json(manifest_path)
    hashes = {str(p): sha256_file(p) for p in (note_path, journal_path, manifest_path)}
    if manifest["output_sha256"] != hashes[str(note_path)]:
        raise ValueError("Original output checksum differs from manifest")
    if manifest["request_log_sha256"] != hashes[str(journal_path)]:
        raise ValueError("Original journal checksum differs from manifest")
    notes, events = read_jsonl(note_path), read_jsonl(journal_path)
    completed, starts, finishes, samples, stages = {}, {}, {}, defaultdict(list), {}
    for event in events:
        kind = event["event"]
        if kind == "operation_completed":
            if stable_hash(event["result"]) != event["result_sha256"]:
                raise ValueError("Invalid generation checkpoint checksum")
            completed[event["operation_id"]] = event["result"]
        elif kind == "http_attempt_started":
            if event["attempt_id"] in starts:
                raise ValueError("Duplicate HTTP attempt")
            starts[event["attempt_id"]] = event
        elif kind == "http_attempt_finished":
            if event["attempt_id"] in finishes:
                raise ValueError("Duplicate HTTP completion")
            finishes[event["attempt_id"]] = event
        elif kind == "gpu_sample":
            samples[event["stage_id"]].append(event)
        elif kind == "stage_finished":
            stages[event["stage_id"]] = event
    if starts.keys() != finishes.keys():
        raise ValueError("Unfinished or unmatched HTTP attempts prevent recovery")
    if len(notes) != manifest["expected_partition_count"]:
        raise ValueError("Incomplete direct-note cohort")
    by_operation = {}
    for note in notes:
        pool = note.get("candidate_pool", [])
        if note.get("method") != "direct" or note.get("status") != "success" or len(pool) != 1:
            raise ValueError("Recovery supports successful direct-only artifacts")
        op = pool[0]["execution_timing"]["operation_id"]
        result = completed[op]
        if result.get("finish_reason") != "stop" or result["text"] != note["generated_note"]:
            raise ValueError("Saved note does not match a complete generation checkpoint")
        if op in by_operation:
            raise ValueError("Duplicate note operation")
        by_operation[op] = note
    if completed.keys() != by_operation.keys():
        raise ValueError("Checkpoint and note operation sets differ")
    allocations = defaultdict(lambda: {"active": 0.0, "wall": 0.0, "attempts": []})
    stage_reports = []
    attempts_by_stage = defaultdict(list)
    for attempt in starts.values():
        if attempt["operation_id"] not in by_operation:
            raise ValueError("Unattributable HTTP attempt")
        attempts_by_stage[attempt["stage_id"]].append(attempt)
    for stage_id, attempts in attempts_by_stage.items():
        stage = stages[stage_id]
        raw = samples[stage_id]
        if len(raw) < 2:
            raise ValueError("Insufficient original GPU samples")
        if any(s["gpu_index"] != manifest["gpu_index"] for s in raw):
            raise ValueError("GPU sample device differs from the original run")
        if any(not 0 <= s["utilization_percent"] <= 100 for s in raw):
            raise ValueError("Invalid GPU utilization sample")
        first_http = min(datetime.fromisoformat(a["logged_at_utc"]) for a in attempts)
        last_http = max(
            datetime.fromisoformat(finishes[a["attempt_id"]]["logged_at_utc"]) for a in attempts
        )
        if (
            datetime.fromisoformat(raw[0]["at_utc"]) > first_http
            or datetime.fromisoformat(raw[-1]["at_utc"]) < last_http
        ):
            raise ValueError("GPU samples do not cover the complete HTTP stage")
        gaps = [b["monotonic_seconds"] - a["monotonic_seconds"] for a, b in zip(raw, raw[1:])]
        if any(g <= 0 for g in gaps):
            raise ValueError("Nonmonotonic GPU samples")
        active = sum(
            g * (a["utilization_percent"] + b["utilization_percent"]) / 200
            for g, a, b in zip(gaps, raw, raw[1:])
        )
        wall = sum(gaps)
        gpu = stage["gpu"]
        if not math.isclose(active, gpu["gpu_active_seconds"], abs_tol=1e-6) or not math.isclose(
            wall, gpu["gpu_wall_seconds"], abs_tol=1e-6
        ):
            raise ValueError("Recomputed GPU measurements differ from original stage summary")
        weights = []
        for attempt in attempts:
            finished = finishes[attempt["attempt_id"]]
            usage = finished.get("usage_raw") or {}
            if not all(
                type(usage.get(k)) is int and usage[k] >= 0
                for k in ("prompt_tokens", "completion_tokens")
            ):
                raise ValueError("Unknown attempt tokens prevent token-weighted allocation")
            weights.append(max(1, usage["prompt_tokens"] + usage["completion_tokens"]))
        total_weight = sum(weights)
        for attempt, weight in zip(attempts, weights):
            allocation = allocations[attempt["operation_id"]]
            allocation["active"] += active * weight / total_weight
            allocation["wall"] += wall * weight / total_weight
            allocation["attempts"].append(attempt["attempt_id"])
        stage_reports.append(
            {
                "stage_id": stage_id,
                "sample_count": len(raw),
                "max_sample_gap_seconds": max(gaps),
                "gpu_active_seconds_estimated": active,
                "gpu_wall_seconds": wall,
                "attempt_count": len(attempts),
                "failed_attempt_count": sum(
                    finishes[a["attempt_id"]]["status"] != "success" for a in attempts
                ),
                "first_sample_utc": raw[0]["at_utc"],
                "last_sample_utc": raw[-1]["at_utc"],
            }
        )
    recovered, wall_rows = [], []
    for op, original in by_operation.items():
        row = copy.deepcopy(original)
        allocation = allocations[op]
        row["gpu_seconds"] = allocation["active"]
        row["gpu_active_seconds_estimated"] = allocation["active"]
        row["gpu_wall_seconds_allocated"] = allocation["wall"]
        row["gpu_allocation_basis"] = "token-weighted active utilization estimate"
        row["gpu_recovery"] = {
            "attempt_ids": allocation["attempts"],
            "includes_failed_attempts": True,
        }
        row["candidate_pool"][0]["gpu_seconds_allocated"] = allocation["active"]
        recovered.append(row)
        wall_row = copy.deepcopy(row)
        wall_row["gpu_seconds"] = allocation["wall"]
        wall_row["gpu_allocation_basis"] = "token-weighted measured stage GPU wall time"
        wall_row["candidate_pool"][0]["gpu_seconds_allocated"] = allocation["wall"]
        wall_rows.append(wall_row)
    report = {
        "recovery_version": 1,
        "recovered_at_utc": utc_now(),
        "source_sha256": hashes,
        "recovery_code_sha256": sha256_file(Path(__file__)),
        "inference_requests_made": 0,
        "note_count": len(notes),
        "http_attempt_count": len(starts),
        "stages": stage_reports,
        "allocation": "Within each stage, weight ALL HTTP attempts by "
        "prompt+completion tokens, then sum by note operation; "
        "includes failed attempts and retries.",
        "limitations": [
            "Per-note allocations are estimates, not per-request GPU profiling.",
            "Measurements cover the whole device; other GPU work cannot be separated.",
            "Wall time excludes server startup and idle gaps between run stages.",
            "Use one cost basis consistently across models; never mix both output files.",
        ],
    }
    for key, field in (
        ("gpu_active_seconds_estimated", "gpu_active_seconds_estimated"),
        ("gpu_wall_seconds", "gpu_wall_seconds_allocated"),
    ):
        report[key] = sum(s[key] for s in stage_reports)
        if not math.isclose(report[key], sum(r[field] for r in recovered), abs_tol=1e-6):
            raise ValueError("Allocated GPU totals do not conserve measured stage totals")
    report["hardware_cost_usd_at_1_per_hour"] = report["gpu_wall_seconds"] / 3600
    if any(sha256_file(Path(p)) != digest for p, digest in hashes.items()):
        raise ValueError("Source artifacts changed during recovery")
    for filename, rows in (("notes.jsonl", recovered), ("notes_wall_cost.jsonl", wall_rows)):
        path = output / filename
        write_jsonl(path, rows)
        derived = {
            **manifest,
            "output_path": str(path),
            "output_sha256": sha256_file(path),
            "gpu_recovery_report": str(output / "recovery.json"),
            "gpu_cost_basis": rows[0]["gpu_allocation_basis"],
            "original_stage_measurements_retained": True,
        }
        write_json(path.with_suffix(path.suffix + ".manifest.json"), derived)
    report["output_sha256"] = {
        f: sha256_file(output / f) for f in ("notes.jsonl", "notes_wall_cost.jsonl")
    }
    write_json(output / "recovery.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import json

    print(json.dumps(recover_direct_gpu(source=args.source, output=args.output), indent=2))
