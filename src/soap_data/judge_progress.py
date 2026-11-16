"""Read judge progress using the slowest unfinished stage for the overall ETA."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .inference_progress import _duration
from .io import read_json


def remaining_eta(stages):
    unfinished = [r for r in stages.values() if r["done"] < r["target"]]
    if any(r["eta_seconds"] is None for r in unfinished):
        return None
    return max((r["eta_seconds"] for r in unfinished), default=0)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "data/evaluations/standard_judges_v1")
    args = parser.parse_args()
    path = args.output / "progress.json"
    if not path.exists():
        print(f"No judge progress yet: {path}")
        return
    state = read_json(path)
    eta = remaining_eta(state["stages"]) if state["status"] in {"running", "completed"} else None
    print(f"Status: {state['status']} | completed: {state['done']:,}/{state['target']:,}")
    limits = state.get("judge_concurrency", {"deepseek": 64, "llama": 4})
    print(
        f"Concurrency: DeepSeek <={limits['deepseek']}; Llama <={limits['llama']}; "
        "shared OpenRouter endpoint <=64. Reasoning off."
    )
    print("Remaining ETA: " + _duration(eta))
    if eta is not None:
        current = datetime.fromisoformat(state["updated_at_utc"])
        finish = current + timedelta(seconds=eta)
        if state["status"] == "completed":
            finish = datetime.fromisoformat(state["finished_at_utc"])
        print(
            "Estimated finish: "
            + finish.astimezone(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S %Z")
        )
    print(
        f"\n{'Stage':<18} {'Done/Total':>12} {'Active':>7} {'HTTP errs':>10} "
        f"{'Pending retry':>14} {'ETA':>16}"
    )
    for name, row in state["stages"].items():
        print(
            f"{name:<18} {row['done']:>5}/{row['target']:<6} {row['in_flight']:>7} "
            f"{row['http_errors']:>10} {row['unresolved_failures']:>14} "
            f"{_duration(row['eta_seconds']):>16}"
        )
    print("\nETA follows the slowest unfinished stage; HTTP errors include previous attempts.")
    print("Updated: " + state["updated_at_utc"])
    age = (
        datetime.now(timezone.utc) - datetime.fromisoformat(state["updated_at_utc"])
    ).total_seconds()
    if state["status"] == "running" and age > 60:
        print(f"Progress has not updated for {int(age)} seconds; inspect the supervisor log.")
    if state.get("error"):
        print("ERROR: " + state["error"])
    if state.get("next_retry_at_utc"):
        print("Next automatic retry: " + state["next_retry_at_utc"])
    print("Log: " + str(args.output / "supervisor.log"))


if __name__ == "__main__":
    main()
