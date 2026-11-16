#!/bin/bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec /home/faizanf/miniconda3/envs/monofacts/bin/python -u - "$PROJECT_ROOT" "${1:-$PROJECT_ROOT/data/runs/rq1_v5_c64}" <<'PY'
import sys
from pathlib import Path

from soap_data.inference_progress import launch_inference
from soap_data.providers import load_api_keys

root, run_dir = map(Path, sys.argv[1:])
load_api_keys(root / ".env")
launch_inference(prepared_path=run_dir / "prepared.json", phase="complete", resume=True)
PY
