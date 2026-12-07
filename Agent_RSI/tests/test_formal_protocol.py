import asyncio
from types import SimpleNamespace

from rsi import formal


def _tasks():
    return [SimpleNamespace(name=f"task-{index:03d}") for index in range(120)]


def _args():
    return SimpleNamespace(
        dataset_root="dataset",
        domain="tb",
        out="out",
        max_evolve_tasks=None,
        validation_tasks=10,
        max_metric_calls=400,
        reflection_minibatch_size=3,
        max_rollouts=400,
        max_iterations=3,
        batch_size=10,
        rollouts=None,
    )


def _config():
    return {"seed": 2026, "task_seed": 0, "agent": {"rollouts_per_task": 3}}


def test_gepa_entry_uses_all_tasks_and_support_alias(monkeypatch):
    captured = {}
    monkeypatch.setattr(formal, "modularrsi_paper_tasks", lambda *args: _tasks())
    monkeypatch.setattr(formal, "FormalRunner", lambda *args: object())

    def fake_run(_runner, train, support, **kwargs):
        captured.update(train=train, support=support, kwargs=kwargs)

    from rsi.baselines import gepa

    monkeypatch.setattr(gepa, "run_gepa", fake_run)
    formal.gepa_baseline(_args(), _config())
    assert len(captured["train"]) == 120
    assert captured["support"] == captured["train"][:10]
    assert captured["kwargs"]["rollouts"] == 3


def test_autosaddler_entry_uses_all_tasks_and_support_alias(monkeypatch):
    captured = {}
    monkeypatch.setattr(formal, "modularrsi_paper_tasks", lambda *args: _tasks())
    monkeypatch.setattr(formal, "FormalRunner", lambda *args: object())

    def fake_run(_runner, train, support, **kwargs):
        captured.update(train=train, support=support, kwargs=kwargs)

    from rsi.baselines import autosaddler

    monkeypatch.setattr(autosaddler, "run_autosaddler", fake_run)
    formal.autosaddler_baseline(_args(), _config())
    assert len(captured["train"]) == 120
    assert captured["support"] == captured["train"][:10]
    assert captured["kwargs"]["rollouts"] == 3


def test_text_reflection_entry_uses_all_tasks(monkeypatch):
    captured = {}
    args = _args()
    args.max_tasks = None
    monkeypatch.setattr(formal, "modularrsi_paper_tasks", lambda *args: _tasks())
    monkeypatch.setattr(formal, "FormalRunner", lambda *args: object())

    async def fake_run(_runner, tasks, **kwargs):
        captured["tasks"] = tasks
        captured.update(kwargs)

    import rsi.baselines.text_reflection as reflection

    monkeypatch.setattr(reflection, "run_text_reflection", fake_run)
    asyncio.run(formal.text_reflection_baseline(args, _config()))
    assert len(captured["tasks"]) == 120
    assert captured["rollouts"] == 3
