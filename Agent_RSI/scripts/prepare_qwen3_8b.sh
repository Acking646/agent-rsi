#!/usr/bin/env bash
set -euo pipefail

# Download the pinned white-box base model with resumable Hugging Face cache
# semantics. The command is safe to interrupt and re-run.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_ROOT/../models/Qwen3-8B}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_ENDPOINT
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" - "$MODEL_ID" "$MODEL_DIR" <<'PY'
import os
import sys
from pathlib import Path

model_id, model_dir = sys.argv[1:]
try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "huggingface_hub is required; install it with "
        "'python -m pip install -U huggingface_hub'"
    ) from exc

Path(model_dir).parent.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id=model_id,
    repo_type="model",
    local_dir=model_dir,
    endpoint=os.environ["HF_ENDPOINT"],
    resume_download=True,
)
print(f"Model path: {model_dir}")
PY

"$PYTHON_BIN" - "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
missing = [name for name in required if not (root / name).is_file()]
weights = list(root.glob("*.safetensors"))
if missing or not weights:
    raise SystemExit(f"Incomplete model: missing={missing}, safetensors={len(weights)}")
config = json.loads((root / "config.json").read_text())
print(f"Model verified: {config.get('model_type')} with {len(weights)} safetensors")
PY
