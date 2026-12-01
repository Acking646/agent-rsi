"""Write reproducibility metadata for every experiment output directory."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.run(["git", "status", "--porcelain"], text=True, capture_output=True, check=True)
        return {"commit": commit, "dirty": bool(status.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_run_manifest(output: Path, config: dict[str, Any]) -> dict[str, Any]:
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str).encode()
    record: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git": _git_info(),
        "config_sha256": hashlib.sha256(canonical).hexdigest(),
        "dataset": config.get("dataset", config.get("evolution_dataset", {})),
        "model": config.get("model", {}),
        "seed": config.get("seed"),
        "packages": {
            name: _package_version(name)
            for name in ("torch", "transformers", "harbor", "numpy", "scikit-learn")
        },
    }
    try:
        import torch

        record["cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "version": torch.version.cuda,
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        record["cuda"] = {"error": f"{type(exc).__name__}: {exc}"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_manifest.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return record
