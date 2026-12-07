"""Reproducible task selection for ModularRSI and local Harbor datasets."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SelectedTask:
    name: str
    path: Path
    split: str
    domain: str


def modularrsi_paper_tasks(
    dataset_root: str | Path,
    domain: str,
    seed: int = 0,
) -> list[SelectedTask]:
    """Return the paper/GitHub evolution set: all 120 manifest-train tasks.

    The ModularRSI release marks exactly 120 tasks per domain as ``train``.
    The upstream launcher uses that split directly (optionally shuffled with
    task seed 0); it does not create our internal 80/20/20 gate split.
    """
    root = Path(dataset_root) / domain
    manifest_path = root / "manifest.json"
    tasks_dir = root / "tasks"
    if not manifest_path.is_file() or not tasks_dir.is_dir():
        raise FileNotFoundError(
            f"Expected ModularRSI domain with manifest.json and tasks/: {root}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [row for row in manifest["tasks"] if row.get("split") == "train"]
    if len(rows) != 120:
        raise ValueError(f"Expected 120 ModularRSI train tasks, found {len(rows)}")
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    selected = []
    for row in rows:
        path = tasks_dir / row["name"]
        if not path.is_dir():
            raise FileNotFoundError(f"Task missing from checkout: {path}")
        selected.append(SelectedTask(row["name"], path, "evolution", domain))
    return selected


def modularrsi_pilot_tasks(
    dataset_root: str | Path,
    domain: str,
    seed: int = 2026,
    count: int = 30,
) -> list[SelectedTask]:
    """Return a deterministic smoke subset without defining a formal split."""
    if not 0 < count <= 120:
        raise ValueError("Pilot task count must be between 1 and 120")
    return [
        SelectedTask(task.name, task.path, "pilot", task.domain)
        for task in modularrsi_paper_tasks(dataset_root, domain, seed)[:count]
    ]


def task_disjoint_folds(
    task_ids: list[str] | tuple[str, ...],
    folds: int = 5,
    seed: int = 2026,
) -> list[set[str]]:
    """Assign each task to one deterministic mechanism-analysis fold.

    These folds are only for task-disjoint probe cross-validation. They do not
    remove tasks from the 120-task ModularRSI evolution set.
    """
    unique = sorted(set(task_ids))
    if folds < 3:
        raise ValueError(
            "At least three folds are required for train/dev/test rotation"
        )
    if len(unique) < folds:
        raise ValueError("The number of tasks must be at least the number of folds")
    random.Random(seed).shuffle(unique)
    result = [set() for _ in range(folds)]
    for index, task_id in enumerate(unique):
        result[index % folds].add(task_id)
    return result


def local_harbor_tasks(
    tasks_dir: str | Path,
    domain: str,
    split: str = "external",
    names: list[str] | None = None,
) -> list[SelectedTask]:
    root = Path(tasks_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Harbor tasks directory does not exist: {root}")
    allowed = set(names or ())
    tasks = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not (path / "task.toml").is_file():
            continue
        if allowed and path.name not in allowed:
            continue
        tasks.append(SelectedTask(path.name, path, split, domain))
    if not tasks:
        raise ValueError(f"No Harbor tasks found under {root}")
    return tasks


def selection_digest(tasks: list[SelectedTask]) -> str:
    value = "\n".join(f"{t.domain}\t{t.split}\t{t.name}" for t in tasks)
    return hashlib.sha256(value.encode()).hexdigest()
