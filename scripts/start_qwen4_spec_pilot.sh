#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="soap-qwen4-spec-pilot"
PYTHON="/home/faizanf/miniconda3/envs/monofacts/bin/python"
OUTPUT="${ROOT}/data/runs/qwen4_spec_pilot_v1"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux session ${SESSION} already exists; monitor it before starting another run." >&2
  exit 1
fi
mkdir -p "${OUTPUT}"
if [[ -n "$(find "${OUTPUT}" -mindepth 1 ! -name supervisor.log -print -quit)" ]]; then
  echo "Refusing to overwrite existing pilot artifacts in ${OUTPUT}." >&2
  exit 1
fi
tmux new-session -d -s "${SESSION}" \
  "cd '${ROOT}' && export PYTHONPATH=src && exec '${PYTHON}' -u scripts/run_qwen4_spec_pilot.py --gpus 0 1 2 3 > '${OUTPUT}/supervisor.log' 2>&1"
tmux set-option -t "${SESSION}" remain-on-exit on
echo "Started ${SESSION}; monitor with: ${ROOT}/scripts/monitor_qwen4_spec_pilot.sh"
