#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/../.venv-agent-rsi/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/runs/alfworld-pilot-$(date -u +%Y%m%d_%H%M%S)}"
MAX_TASKS="${MAX_TASKS:-1}"
ROLLOUTS="${ROLLOUTS:-1}"
MAX_STEPS="${MAX_STEPS:-3}"

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" -m rsi.alfworld_formal \
  --config configs/alfworld_study.json \
  pilot --out "$OUTPUT_DIR" --max-tasks "$MAX_TASKS" --rollouts "$ROLLOUTS" \
  --max-steps "$MAX_STEPS"
