"""Background-run supervision and incremental progress/ETA reporting."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .inference_plan import (
    _verify_endpoint_models,
    execute_inference,
    request_counts,
    restart_inference_servers,
    serving_contract,
)
from .io import read_json, write_json
from .telemetry import utc_now


class JournalProgress:
    """Read only newly appended complete JSONL lines; deduplicate checkpoint updates."""

    def __init__(self, path: Path, target: int, *, rate_since: datetime | None = None):
        self.path = path
        self.target = target
        self.rate_since = rate_since
        self.session_completed: set[str] = set()
        self.offset = 0
        self.completed: set[str] = set()
        self.active: set[str] = set()
        self.failed_operations: set[str] = set()
        self.first_request_at: datetime | None = None
        self.http_errors = 0
        self.attempts = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.stage = "pending"
        self.limit_overrides: dict[str, int] = {}

    def read(self, now: datetime) -> dict[str, Any]:
        if self.path.exists():
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith(b"\n"):
                        self.offset = start
                        break
                    row = json.loads(line)
                    self.offset = stream.tell()
                    event = row.get("event")
                    if event == "stage_started":
                        self.stage = row["stage"]
                    elif event == "http_attempt_started":
                        self.attempts += 1
                        self.active.add(row["attempt_id"])
                        started = datetime.fromisoformat(row["logged_at_utc"])
                        if self.first_request_at is None and (
                            self.rate_since is None or started >= self.rate_since
                        ):
                            self.first_request_at = started
                    elif event == "http_attempt_finished":
                        self.active.discard(row["attempt_id"])
                        self.http_errors += int(row["status"] != "success")
                        raw = row.get("usage_raw") or {}
                        self.input_tokens += raw.get("prompt_tokens", raw.get("input_tokens", 0))
                        self.output_tokens += raw.get(
                            "completion_tokens", raw.get("output_tokens", 0)
                        )
                    elif event == "http_attempt_abandoned":
                        self.active.discard(row["attempt_id"])
                    elif event == "operation_completed":
                        if (
                            not row.get("result", {}).get("checkpoint_origin")
                            and row["operation_id"] not in self.completed
                            and (
                                self.rate_since is None
                                or datetime.fromisoformat(row["logged_at_utc"]) >= self.rate_since
                            )
                        ):
                            self.session_completed.add(row["operation_id"])
                        self.completed.add(row["operation_id"])
                        self.failed_operations.discard(row["operation_id"])
                    elif event == "operation_failed":
                        self.failed_operations.add(row["operation_id"])
                    elif event == "output_token_limit_override":
                        self.limit_overrides[row["operation_id"]] = row["max_tokens"]
        elapsed = (now - self.first_request_at).total_seconds() if self.first_request_at else 0
        done = len(self.completed)
        session_done = len(self.session_completed)
        rate = session_done / elapsed if elapsed > 0 and session_done else None
        remaining = max(0, self.target - done)
        eta = remaining / rate if rate and session_done >= 8 else None
        if not remaining:
            eta = 0.0
        return {
            "done": done,
            "cached_at_launch": done - session_done,
            "completed_this_launch": session_done,
            "target": self.target,
            "percent": 100 * done / self.target,
            "requests_per_minute": rate * 60 if rate else None,
            "eta_seconds": eta,
            "in_flight": len(self.active),
            "http_attempts": self.attempts,
            "http_errors": self.http_errors,
            "unresolved_failures": len(self.failed_operations),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "stage": self.stage,
            "output_token_limit_overrides": self.limit_overrides,
            "elapsed_seconds": elapsed,
        }


def launch_inference(
    *,
    prepared_path: Path,
    phase: str = "drafts",
    resume: bool = False,
    restart_servers: bool = False,
) -> dict[str, Any]:
    """Run in a persistent session. Progress/ETA remain readable without attaching to it."""
    prepared = read_json(prepared_path)
    plan = read_json(Path(prepared["plan_path"]))
    output = Path(prepared["output_root"])
    counts = request_counts(plan["models"])
    rate_since = datetime.now(timezone.utc)
    trackers = {}
    for model, count in zip(plan["models"], counts, strict=True):
        target = (
            count["draft_requests"]
            if phase == "drafts"
            else (
                count["local_requests_total"]
                + count["feedback_requests"]
                + count["reranking_requests"]
            )
        )
        trackers[model["name"]] = JournalProgress(
            output / model["name"] / "requests.jsonl", target, rate_since=rate_since
        )
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "started_at_utc": utc_now(),
        "phase": phase,
        "concurrency_per_endpoint": plan["concurrency"],
        "max_output_tokens": plan["max_tokens"],
        "max_model_len": plan["max_model_len"],
        "status": "starting",
        "error": None,
    }

    def update():
        now = datetime.now(timezone.utc)
        rows = {name: tracker.read(now) for name, tracker in trackers.items()}
        unknown = any(
            row["eta_seconds"] is None for row in rows.values() if row["done"] < row["target"]
        )
        eta = None if unknown else max((r["eta_seconds"] or 0 for r in rows.values()), default=0)
        if state["status"] == "failed":
            eta = None
        state.update(
            {
                "updated_at_utc": now.isoformat(),
                "models": rows,
                "done": sum(r["done"] for r in rows.values()),
                "target": sum(r["target"] for r in rows.values()),
                "eta_seconds": eta,
                "estimated_finish_at_utc": (now + timedelta(seconds=eta)).isoformat()
                if eta is not None
                else None,
            }
        )
        write_json(output / "progress.json", state)

    update()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            if restart_servers:
                state["status"] = "restarting_servers"
                update()
                future = executor.submit(restart_inference_servers, prepared_path=prepared_path)
                while not future.done():
                    update()
                    time.sleep(2)
                future.result()
            state["status"] = "waiting_for_model_startup"
            update()
            deadline = time.monotonic() + 1200
            seen_pids: dict[str, int] = {}
            while True:
                contracts = serving_contract(plan)
                for server in contracts:
                    if server.get("pid") is not None:
                        seen_pids[server["model"]] = server["pid"]
                    elif server["model"] in seen_pids:
                        raise RuntimeError(
                            f"{server['model']} exited during startup; inspect vllm/vllm_logs"
                        )
                state["servers"] = contracts
                if all(server["ready"] for server in contracts):
                    try:
                        _verify_endpoint_models(plan)
                        break
                    except ValueError as exc:
                        if "not ready" not in str(exc):
                            raise
                if time.monotonic() > deadline:
                    raise TimeoutError("Model servers did not become ready within 20 minutes")
                update()
                time.sleep(5)
            state["status"] = "running"
            update()
            future = executor.submit(
                execute_inference, prepared_path=prepared_path, phase=phase, resume=resume
            )
            while not future.done():
                update()
                time.sleep(5)
            result = future.result()
        state["status"] = "completed"
        state["finished_at_utc"] = utc_now()
        update()
        print(json.dumps(result, indent=2), flush=True)
        return result
    except BaseException as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["finished_at_utc"] = utc_now()
        update()
        traceback.print_exc()
        raise


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "estimating"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s"


def display_progress(run_dir: Path) -> str:
    path = run_dir / "progress.json"
    if not path.exists():
        return f"No progress file yet: {path}"
    state = read_json(path)
    lines = [
        f"Status: {state['status']} | phase: {state['phase']} | "
        f"concurrency: {state['concurrency_per_endpoint']} per endpoint",
        f"Progress: {state['done']:,}/{state['target']:,} | "
        f"overall ETA: {_duration(state['eta_seconds'])}",
    ]
    if state.get("max_output_tokens"):
        lines.append(
            f"Output limit: {state['max_output_tokens']:,} tokens | "
            f"context: {state['max_model_len']:,} tokens"
        )
    if all("cached_at_launch" in row for row in state["models"].values()):
        cached = sum(row["cached_at_launch"] for row in state["models"].values())
        fresh = sum(row["completed_this_launch"] for row in state["models"].values())
        lines.append(f"Cached at launch: {cached:,} | completed this launch: {fresh:,}")
    started = datetime.fromisoformat(state["started_at_utc"]).astimezone(
        ZoneInfo("America/Los_Angeles")
    )
    lines.append("Run started: " + started.strftime("%Y-%m-%d %H:%M:%S %Z"))
    if state.get("estimated_finish_at_utc"):
        finish = datetime.fromisoformat(state["estimated_finish_at_utc"]).astimezone(
            ZoneInfo("America/Los_Angeles")
        )
        lines.append("Estimated finish: " + finish.strftime("%Y-%m-%d %H:%M:%S %Z"))
    lines += [
        "",
        f"{'Model':<14} {'Done/Total':>12} {'%':>6} {'Req/min':>9} "
        f"{'Active':>7} {'Errors':>7} {'ETA':>14}",
    ]
    for name, row in state["models"].items():
        rate = f"{row['requests_per_minute']:.1f}" if row["requests_per_minute"] else "--"
        lines.append(
            f"{name:<14} {row['done']:>5}/{row['target']:<6} {row['percent']:>5.1f} "
            f"{rate:>9} {row['in_flight']:>7} {row['http_errors']:>7} "
            f"{_duration(row['eta_seconds']):>14}"
        )
    lines += [
        "",
        "ETA uses this launch's completion rates; feedback/revision/reranking speeds differ.",
        "Updated: " + state["updated_at_utc"],
    ]
    for name, row in state["models"].items():
        if row.get("output_token_limit_overrides"):
            caps = sorted(set(row["output_token_limit_overrides"].values()))
            lines.append(
                f"Higher-limit retries: {name}: {len(row['output_token_limit_overrides'])} "
                f"request(s), output cap {caps} tokens"
            )
    if state.get("error"):
        lines.append("ERROR: " + state["error"])
    lines.append("Run log: " + str(run_dir / "supervisor.log"))
    return "\n".join(lines)
