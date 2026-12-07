import json

from rsi.alfworld_formal import load_config
from rsi.alfworld_runner import select_alfworld_tasks
from rsi.contracts import HarnessModule
from rsi.harness.schema import HarnessSpec


def _game(root, split, index, *, solvable=True, marker=""):
    task = root / "json_2.1.1" / split / f"task-{index:03d}{marker}"
    task.mkdir(parents=True)
    (task / "game.tw-pddl").write_text(
        json.dumps({"solvable": solvable}), encoding="utf-8"
    )
    (task / "traj_data.json").write_text(
        json.dumps({"task_type": "pick_and_place_simple"}), encoding="utf-8"
    )


def test_alfworld_selection_is_deterministic_and_filters_games(tmp_path):
    for index in range(8):
        _game(tmp_path, "train", index)
    _game(tmp_path, "train", 8, solvable=False)
    _game(tmp_path, "train", 9, marker="-movable")
    first = select_alfworld_tasks(tmp_path, "train", 5, seed=2026)
    second = select_alfworld_tasks(tmp_path, "train", 5, seed=2026)
    assert len(first.tasks) == 5
    assert [task.name for task in first.tasks] == [task.name for task in second.tasks]
    assert first.digest == second.digest
    assert {task.domain for task in first.tasks} == {"alfworld"}
    assert {task.split for task in first.tasks} == {"train"}


def test_alfworld_harness_uses_environment_actions_and_won_signal():
    harness = HarnessSpec.alfworld_baseline()
    tool = harness.modules[HarnessModule.TOOL_USE]
    completion = harness.modules[HarnessModule.COMPLETION_DETECTION]
    assert harness.version_id == "alfworld-h0"
    assert tool.parameters["tool"] == "alfworld_action"
    assert completion.parameters["require_environment_win"] is True
    assert "shell" not in harness.prompt().lower()


def test_alfworld_config_paths_resolve_relative_to_config(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "base.yaml").write_text("env: {}\n", encoding="utf-8")
    (tmp_path / "model").mkdir()
    config = {
        "alfworld": {"data_root": "data", "base_config": "base.yaml"},
        "model": {"id": "model"},
    }
    path = tmp_path / "study.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    loaded = load_config(path)
    assert loaded["alfworld"]["data_root"] == str((tmp_path / "data").resolve())
    assert loaded["alfworld"]["base_config"] == str((tmp_path / "base.yaml").resolve())
    assert loaded["model"]["id"] == str((tmp_path / "model").resolve())
