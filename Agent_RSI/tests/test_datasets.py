import json

from rsi.datasets import (
    modularrsi_paper_tasks,
    modularrsi_pilot_tasks,
    selection_digest,
    task_disjoint_folds,
)


def _dataset(tmp_path):
    domain = tmp_path / "tb"
    tasks = domain / "tasks"
    tasks.mkdir(parents=True)
    rows = []
    for index in range(120):
        name = f"task-{index:03d}"
        (tasks / name).mkdir()
        rows.append({"name": name, "split": "train"})
    (domain / "manifest.json").write_text(json.dumps({"tasks": rows}), encoding="utf-8")


def test_paper_protocol_uses_all_120_train_tasks(tmp_path):
    _dataset(tmp_path)
    selected = modularrsi_paper_tasks(tmp_path, "tb", seed=0)
    assert len(selected) == 120
    assert {task.split for task in selected} == {"evolution"}
    assert selection_digest(selected) == selection_digest(
        modularrsi_paper_tasks(tmp_path, "tb", seed=0)
    )


def test_pilot_is_subset_not_formal_split(tmp_path):
    _dataset(tmp_path)
    pilot = modularrsi_pilot_tasks(tmp_path, "tb", seed=2026, count=30)
    all_tasks = modularrsi_paper_tasks(tmp_path, "tb", seed=2026)
    assert len(pilot) == 30
    assert {task.split for task in pilot} == {"pilot"}
    assert [task.name for task in pilot] == [task.name for task in all_tasks[:30]]


def test_task_disjoint_folds_cover_all_tasks_once():
    task_ids = [f"task-{index:03d}" for index in range(120)]
    folds = task_disjoint_folds(task_ids, folds=5, seed=2026)
    assert [len(fold) for fold in folds] == [24] * 5
    assert set().union(*folds) == set(task_ids)
    assert sum(len(fold) for fold in folds) == len(set().union(*folds))
    assert folds == task_disjoint_folds(task_ids, folds=5, seed=2026)
