#!/bin/bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT/src"
exec /home/faizanf/miniconda3/envs/monofacts/bin/python \
  -m soap_data.judge_progress "$@"
