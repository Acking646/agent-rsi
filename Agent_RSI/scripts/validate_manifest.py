#!/usr/bin/env python3
"""Validate a checked-out ModularRSI dataset against the tracked manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED_SPLITS = {"train": 120, "pool": 880}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_domain(dataset_root: Path, tracked_dir: Path, domain: str) -> dict:
    local_manifest = dataset_root / domain / "manifest.json"
    tracked_manifest = tracked_dir / f"{domain}_manifest.json"
    tasks_dir = dataset_root / domain / "tasks"
    if not local_manifest.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {local_manifest}")
    if not tracked_manifest.is_file():
        raise FileNotFoundError(f"Missing tracked manifest: {tracked_manifest}")
    if not tasks_dir.is_dir():
        raise FileNotFoundError(f"Missing task directory: {tasks_dir}")

    local = json.loads(local_manifest.read_text(encoding="utf-8"))
    tracked = json.loads(tracked_manifest.read_text(encoding="utf-8"))
    if local != tracked:
        raise ValueError(f"{domain}: local manifest differs from tracked manifest")

    rows = local.get("tasks", [])
    counts = {split: sum(row.get("split") == split for row in rows) for split in EXPECTED_SPLITS}
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"{domain}: unexpected split counts: {counts}")

    names = [str(row.get("name", "")) for row in rows]
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError(f"{domain}: task names are missing or duplicated")

    missing = []
    missing_task_toml = []
    for name in names:
        task = tasks_dir / name
        if not task.is_dir():
            missing.append(name)
        elif not (task / "task.toml").is_file():
            missing_task_toml.append(name)
    if missing or missing_task_toml:
        raise ValueError(
            f"{domain}: missing task dirs={missing[:3]}, missing task.toml={missing_task_toml[:3]}"
        )

    return {
        "domain": domain,
        "manifest_sha256": sha256_file(local_manifest),
        "task_tree_digest_sha256": local.get("task_tree_digest_sha256"),
        "train": counts["train"],
        "pool": counts["pool"],
        "task_count": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--tracked-manifest-dir",
        type=Path,
        default=Path("data/manifests"),
    )
    parser.add_argument("--domains", nargs="+", choices=("tb", "swe"), default=("tb", "swe"))
    args = parser.parse_args()

    report = [
        validate_domain(args.dataset_root, args.tracked_manifest_dir, domain)
        for domain in args.domains
    ]
    print(json.dumps({"dataset_root": str(args.dataset_root), "domains": report}, indent=2))


if __name__ == "__main__":
    main()
