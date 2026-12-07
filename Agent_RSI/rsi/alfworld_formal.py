"""Container-free ALFWorld entry point for Agent RSI and baselines."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from rsi.alfworld_runner import AlfworldRunner, select_alfworld_tasks
from rsi.evolution.version_store import VersionStore
from rsi.formal import _append_jsonl, _paired_gate, _write_json
from rsi.harness.compiler import HarnessCompiler


def _tasks(config, split: str, count: int | None):
    return select_alfworld_tasks(
        config["alfworld"]["data_root"], split, count, int(config["task_seed"])
    ).tasks


async def pilot(args, config):
    tasks = _tasks(config, args.split, args.max_tasks or 1)
    runner = AlfworldRunner(config, args.out)
    records = await runner.run_tasks(
        tasks,
        runner.baseline_harness(),
        "pilot",
        args.rollouts or 1,
    )
    if args.diagnose:
        runner.diagnose(records, runner.baseline_harness(), "pilot-diagnosis")


async def react(args, config):
    tasks = _tasks(config, args.split, args.max_tasks)
    runner = AlfworldRunner(config, args.out)
    await runner.run_tasks(
        tasks,
        runner.baseline_harness(),
        "react",
        args.rollouts or int(config["agent"]["rollouts_per_task"]),
    )


async def reflexion(args, config):
    from rsi.baselines.text_reflection import run_text_reflection

    tasks = _tasks(config, args.split, args.max_tasks)
    runner = AlfworldRunner(config, args.out)
    await run_text_reflection(
        runner,
        tasks,
        rollouts=args.rollouts or int(config["agent"]["rollouts_per_task"]),
    )


async def evolve(args, config):
    tasks = _tasks(config, "train", args.max_tasks or 120)
    runner = AlfworldRunner(config, args.out)
    compiler = HarnessCompiler()
    store = VersionStore(args.out / "lineage")
    active = store.initialize(runner.baseline_harness())
    rollouts = args.rollouts or int(config["agent"]["rollouts_per_task"])
    support_tasks = _tasks(config, "valid_seen", args.support_tasks)
    for generation in range(args.generations):
        prefix = f"generation-{generation:02d}"
        parent_records = await runner.run_tasks(
            tasks, active, prefix + "/parent", rollouts
        )
        failed_records = [record for record in parent_records if not record.success]
        diagnosed = runner.diagnose(
            failed_records[: args.candidates], active, prefix + "/diagnosis"
        )
        unique = {}
        for record, proposal in diagnosed:
            unique.setdefault(proposal.proposal_id, (record, proposal))
        candidates = list(unique.values())[: args.candidates]
        if not candidates:
            break
        parent_support = await runner.run_tasks(
            support_tasks, active, prefix + "/parent-support", rollouts
        )
        evaluated = []
        for index, (source_record, proposal) in enumerate(candidates):
            try:
                compiled = compiler.compile(active, proposal)
            except (TypeError, ValueError) as exc:
                _append_jsonl(
                    runner.output / prefix / "invalid_candidates.jsonl",
                    {
                        "proposal": asdict(proposal),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                continue
            if compiled.child.version_id == active.version_id:
                continue
            source_tasks = [
                task for task in tasks if task.name == source_record.task.task_id
            ]
            same_parent = [
                record
                for record in parent_records
                if record.task.task_id == source_record.task.task_id
            ]
            candidate_same = await runner.run_tasks(
                source_tasks,
                compiled.child,
                prefix + f"/candidate-{index:02d}-same-task",
                rollouts,
            )
            candidate_support = await runner.run_tasks(
                support_tasks,
                compiled.child,
                prefix + f"/candidate-{index:02d}-support",
                rollouts,
            )
            decision = _paired_gate(
                parent_support,
                candidate_support,
                same_parent,
                candidate_same,
                args.min_gain,
                args.max_regression,
            )
            evaluated.append((decision, compiled, source_record.run_id))
        if not evaluated:
            break
        _write_json(
            runner.output / prefix / "candidate_evaluations.json",
            [
                {
                    "decision": asdict(decision),
                    "proposal": asdict(compiled.proposal),
                    "candidate_version": compiled.child.version_id,
                    "diff": compiled.diff,
                    "source_run": source,
                }
                for decision, compiled, source in evaluated
            ],
        )
        decision, best, source = max(
            evaluated,
            key=lambda item: (
                item[0].accepted,
                item[0].candidate_score - item[0].parent_score,
                -item[0].regression_rate,
            ),
        )
        active = store.decide(
            active,
            best.child,
            decision,
            {"generation": generation, "source_run": source, "diff": best.diff},
        )
        if not decision.accepted:
            break


def gepa(args, config):
    """Run the official GEPA optimizer without a container runtime."""
    from rsi.baselines.gepa import run_gepa

    runner = AlfworldRunner(config, args.out)
    return run_gepa(
        runner,
        _tasks(config, "train", args.max_tasks or 120),
        _tasks(config, "valid_seen", args.support_tasks),
        max_metric_calls=args.max_metric_calls,
        reflection_minibatch_size=args.reflection_minibatch_size,
        rollouts=args.rollouts or int(config["agent"]["rollouts_per_task"]),
    )


def autosaddler(args, config):
    """Run the official AutoSaddler V2 engine without a container runtime."""
    from rsi.baselines.autosaddler import run_autosaddler

    runner = AlfworldRunner(config, args.out)
    return run_autosaddler(
        runner,
        _tasks(config, "train", args.max_tasks or 120),
        _tasks(config, "valid_seen", args.support_tasks),
        max_rollouts=args.max_rollouts,
        max_iterations=args.max_iterations,
        batch_size=args.batch_size,
        rollouts=args.rollouts or int(config["agent"]["rollouts_per_task"]),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/alfworld_study.json")
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("pilot", "react", "reflexion", "evolve", "gepa", "autosaddler"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--rollouts", type=int)
        command.add_argument("--max-tasks", type=int)
        command.add_argument("--max-steps", type=int)
        if name != "evolve":
            command.add_argument(
                "--split",
                choices=("train", "valid_seen", "valid_unseen"),
                default="train",
            )
        if name == "pilot":
            command.add_argument("--diagnose", action="store_true")
        if name == "evolve":
            command.add_argument("--generations", type=int, default=3)
            command.add_argument("--candidates", type=int, default=3)
            command.add_argument("--support-tasks", type=int, default=20)
            command.add_argument("--min-gain", type=float, default=0.01)
            command.add_argument("--max-regression", type=float, default=0.05)
        if name == "gepa":
            command.add_argument("--support-tasks", type=int, default=20)
            command.add_argument("--max-metric-calls", type=int, default=1200)
            command.add_argument("--reflection-minibatch-size", type=int, default=3)
        if name == "autosaddler":
            command.add_argument("--support-tasks", type=int, default=20)
            command.add_argument("--max-rollouts", type=int, default=1200)
            command.add_argument("--max-iterations", type=int, default=3)
            command.add_argument("--batch-size", type=int, default=10)
    return parser.parse_args()


def load_config(path: Path):
    config = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for key in ("data_root", "base_config"):
        value = Path(config["alfworld"][key])
        if not value.is_absolute():
            config["alfworld"][key] = str((base / value).resolve())
    model = Path(config["model"]["id"])
    if not model.is_absolute() and (base / model).exists():
        config["model"]["id"] = str((base / model).resolve())
    return config


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise SystemExit("--max-steps must be positive")
        config["agent"]["max_steps"] = args.max_steps
    if args.out.exists():
        raise SystemExit("--out must be a new directory")
    entry = {
        "pilot": pilot,
        "react": react,
        "reflexion": reflexion,
        "evolve": evolve,
        "gepa": gepa,
        "autosaddler": autosaddler,
    }[args.command]
    if args.command in {"gepa", "autosaddler"}:
        entry(args, config)
    else:
        asyncio.run(entry(args, config))


if __name__ == "__main__":
    main()
