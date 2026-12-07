"""Collect all paper-train activations and run task-disjoint cross-validation."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rsi.datasets import modularrsi_paper_tasks, task_disjoint_folds
from rsi.formal import FormalRunner, _write_json
from rsi.harness.schema import HarnessSpec
from rsi.mechanism.probe import load_rows, run


async def collect(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tasks = modularrsi_paper_tasks(
        args.dataset_root, args.domain, int(config.get("task_seed", 0))
    )[: args.max_tasks or None]
    runner = FormalRunner(config, args.out)
    harness = HarnessSpec.baseline()
    rollouts = args.rollouts or config["agent"]["rollouts_per_task"]

    records = await runner.run_tasks(
        tasks, harness, "all-paper-train/episodes", rollouts
    )
    runner.diagnose(records, harness, "all-paper-train/diagnosis")
    diagnosis_path = args.out / "all-paper-train" / "diagnosis" / "diagnoses.jsonl"
    if not diagnosis_path.is_file():
        raise RuntimeError(
            "The paper-train run produced no failed episodes to diagnose"
        )

    rows = load_rows(diagnosis_path)
    folds = task_disjoint_folds(
        [row["task_id"] for row in rows], args.folds, int(config["seed"])
    )
    reports = []
    for test_index in range(args.folds):
        dev_index = (test_index + 1) % args.folds
        test_ids, dev_ids = folds[test_index], folds[dev_index]
        train_ids = set().union(
            *(
                fold
                for index, fold in enumerate(folds)
                if index not in {test_index, dev_index}
            )
        )
        subsets = {
            "train": [row for row in rows if row["task_id"] in train_ids],
            "dev": [row for row in rows if row["task_id"] in dev_ids],
            "test": [row for row in rows if row["task_id"] in test_ids],
        }
        reports.append(
            {
                "fold": test_index,
                "task_counts": {
                    name: len({r["task_id"] for r in values})
                    for name, values in subsets.items()
                },
                "report": run(subsets["train"], subsets["dev"], subsets["test"]),
            }
        )
    _write_json(
        args.out / "probe_report.json",
        {
            "protocol": "all-120-paper-train-task-grouped-cv",
            "evolution_task_count": len(tasks),
            "diagnosed_task_count": len({row["task_id"] for row in rows}),
            "folds": reports,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/formal_study.json")
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--domain", choices=("tb", "swe"), default="tb")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rollouts", type=int)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("--out must be a new directory")
    asyncio.run(collect(args))


if __name__ == "__main__":
    main()
