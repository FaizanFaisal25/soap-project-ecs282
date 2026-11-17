#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:-${ROOT}/data/runs/qwen4_spec_pilot_v1}"
PYTHON="/home/faizanf/miniconda3/envs/monofacts/bin/python"

if [[ ! -f "${OUTPUT}/progress.jsonl" ]]; then
  echo "No Qwen4 speculative pilot progress log found at ${OUTPUT}/progress.jsonl"
  exit 1
fi

"${PYTHON}" - "${OUTPUT}" <<'PY'
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

root = Path(sys.argv[1])
events = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines() if line]
manifest_path = root / "manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
configurations = [c["name"] for c in manifest.get("configurations", [])]
completed = {e["configuration"] for e in events if e["event"] == "configuration_completed"}
failed = [e for e in events if e["event"] in {"request_failed", "pilot_failed"}]
request_counts = Counter(
    e["configuration"] for e in events if e["event"] == "request_completed"
)
request_started = {
    e["configuration"] for e in events
    if e["event"] == "configuration_requests_started" and e["configuration"] not in completed
}
server_started = {
    e["configuration"] for e in events
    if e["event"] == "server_starting" and e["configuration"] not in completed
}
server_ready = {
    e["configuration"] for e in events
    if e["event"] == "server_ready" and e["configuration"] not in completed
}
current = [name for name in configurations if name in request_started]
starting = [
    name for name in configurations
    if name in server_started and name not in server_ready and name not in request_started
]
ready_to_run = [
    name for name in configurations
    if name in server_ready and name not in request_started and name not in completed
]
waiting_for_wave = [
    name for name in configurations
    if name not in completed and name not in request_started and name not in server_started
]
finished = [datetime.fromisoformat(e["at_utc"]) for e in events if e["event"] == "request_completed"]
now = datetime.now(timezone.utc)
done = sum(request_counts.values())
target = int(manifest.get("measured_request_count", len(configurations) * 64))
eta = None
if len(finished) >= 16 and done < target:
    elapsed = (now - min(finished)).total_seconds()
    rate = done / elapsed if elapsed > 0 else 0
    if rate:
        eta = timedelta(seconds=(target - done) / rate)

print(f"Status: {manifest.get('status', 'starting')}")
print(f"Configurations: {len(completed)}/{len(configurations)} complete")
print(f"Measured requests: {done}/{target}")
if current:
    print(f"Generating: {', '.join(current)}")
elif starting:
    print(f"Waiting for server startup: {', '.join(starting)}")
    if ready_to_run:
        print(f"Servers ready, preparing workload: {', '.join(ready_to_run)}")
elif ready_to_run:
    print(f"Servers ready, preparing workload: {', '.join(ready_to_run)}")
elif waiting_for_wave:
    print(f"Waiting for next wave: {', '.join(waiting_for_wave)}")
else:
    print("No active configurations reported")
for name in configurations:
    print(f"  {name}: {request_counts[name]}/64 requests" + (" (complete)" if name in completed else ""))
if eta is not None:
    finish = now + eta
    print(f"Rough ETA: {eta} (around {finish.astimezone().strftime('%Y-%m-%d %H:%M %Z')})")
elif done < target:
    print("Rough ETA: collecting enough completed requests")
print(f"Errors: {len(failed)}")
if failed:
    print(json.dumps(failed[-3:], indent=2))
log = root / "supervisor.log"
if log.exists():
    print("\nRecent supervisor output:")
    print("\n".join(log.read_text(errors="replace").splitlines()[-12:]))
PY
