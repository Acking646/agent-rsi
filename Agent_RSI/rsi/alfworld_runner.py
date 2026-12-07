"""Container-free ALFWorld runner for Agent RSI experiments."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rsi.adapters.harbor_agent import _extract_json, get_model
from rsi.contracts import AgentStep, EpisodeRecord, HarnessModule, TaskRef
from rsi.datasets import SelectedTask
from rsi.formal import FormalRunner, _append_jsonl, _write_json
from rsi.harness.schema import HarnessSpec


@dataclass(frozen=True)
class AlfworldSelection:
    tasks: list[SelectedTask]
    digest: str


def select_alfworld_tasks(
    data_root: str | Path,
    split: str,
    count: int | None,
    seed: int,
) -> AlfworldSelection:
    """Select solvable text games deterministically from an official split."""
    split_names = {
        "train": "train",
        "valid_seen": "valid_seen",
        "valid_unseen": "valid_unseen",
    }
    if split not in split_names:
        raise ValueError(f"Unknown ALFWorld split: {split}")
    root = Path(data_root).resolve() / "json_2.1.1" / split_names[split]
    if not root.is_dir():
        raise FileNotFoundError(f"ALFWorld split is missing: {root}")
    candidates: list[SelectedTask] = []
    for game_file in root.rglob("game.tw-pddl"):
        task_dir = game_file.parent
        raw_path = task_dir / "traj_data.json"
        if (
            not raw_path.is_file()
            or "movable" in str(task_dir)
            or "Sliced" in str(task_dir)
        ):
            continue
        game = json.loads(game_file.read_text(encoding="utf-8"))
        if not game.get("solvable", False):
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        relative = task_dir.relative_to(root).as_posix()
        task_id = hashlib.sha256(relative.encode()).hexdigest()[:16]
        candidates.append(
            SelectedTask(
                name=f"{raw.get('task_type', 'unknown')}--{task_id}",
                path=task_dir,
                split=split,
                domain="alfworld",
            )
        )
    candidates.sort(key=lambda task: task.name)
    random.Random(seed).shuffle(candidates)
    if count is not None:
        if not 0 < count <= len(candidates):
            raise ValueError(
                f"Requested {count} tasks from {split}, available {len(candidates)}"
            )
        candidates = candidates[:count]
    payload = "\n".join(f"{task.split}\t{task.name}" for task in candidates)
    return AlfworldSelection(candidates, hashlib.sha256(payload.encode()).hexdigest())


class AlfworldRunner(FormalRunner):
    """Run Qwen directly against ALFWorld's safe text environment."""

    @staticmethod
    def baseline_harness() -> HarnessSpec:
        return HarnessSpec.alfworld_baseline()

    def __init__(self, config: dict[str, Any], output: Path):
        super().__init__(config, output)
        alfworld = config["alfworld"]
        self.data_root = Path(alfworld["data_root"]).resolve()
        os.environ.setdefault("ALFWORLD_DATA", str(self.data_root))
        base_path = Path(alfworld["base_config"]).resolve()
        self.env_config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        self.env_config["dataset"].update(
            {
                "data_path": str(self.data_root / "json_2.1.1" / "train"),
                "eval_id_data_path": str(self.data_root / "json_2.1.1" / "valid_seen"),
                "eval_ood_data_path": str(
                    self.data_root / "json_2.1.1" / "valid_unseen"
                ),
            }
        )
        self.env_config["logic"].update(
            {
                "domain": str(self.data_root / "logic" / "alfred.pddl"),
                "grammar": str(self.data_root / "logic" / "alfred.twl2"),
            }
        )
        self.env_config["env"]["type"] = "AlfredTWEnv"
        self.env_config["general"]["training_method"] = "dagger"
        self.env_config["dagger"]["training"]["max_nb_steps_per_episode"] = int(
            self.agent.get("max_steps", 30)
        )

    def _make_environment(self, task: SelectedTask):
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

        manager = AlfredTWEnv.__new__(AlfredTWEnv)
        manager.config = self.env_config
        manager.train_eval = "eval_out_of_distribution"
        manager.game_files = [str(task.path / "game.tw-pddl")]
        manager.num_games = 1
        return manager.init_env(batch_size=1)

    @staticmethod
    def _system_prompt(harness: HarnessSpec, reflection_memory: str) -> str:
        prompt = (
            "You are an agent in the ALFWorld text environment. Achieve the household "
            "goal using only supplied admissible actions. Return exactly one JSON object: "
            '{"reflection":"brief state update","action":"exact admissible action"}. '
            "Never invent an action and never output shell commands.\n\n"
            + harness.prompt()
        )
        if reflection_memory:
            prompt += (
                "\n\nFailure reflection from a previous attempt:\n" + reflection_memory
            )
        return prompt

    @staticmethod
    def _observation(
        observation: str, admissible: list[str], harness: HarnessSpec
    ) -> str:
        actions = "\n".join(f"- {action}" for action in sorted(admissible))
        text = f"Observation:\n{observation}\n\nAdmissible actions:\n{actions}"
        limit = int(
            harness.parameter(HarnessModule.OBSERVATION_MANAGEMENT, "max_chars", 8000)
        )
        if len(text) <= limit:
            return text
        return text[: limit // 2] + "\n[...truncated...]\n" + text[-limit // 2 :]

    @staticmethod
    def _trim_messages(
        messages: list[dict[str, str]], harness: HarnessSpec
    ) -> list[dict[str, str]]:
        limit = int(
            harness.parameter(HarnessModule.CONTEXT_MANAGEMENT, "max_step_messages", 24)
        )
        if len(messages) <= limit + 2:
            return messages
        removed = messages[2:-limit]
        summary_limit = int(
            harness.parameter(HarnessModule.CONTEXT_MANAGEMENT, "summary_chars", 5000)
        )
        summary = "\n".join(row["content"] for row in removed)[-summary_limit:]
        return (
            messages[:2]
            + [{"role": "user", "content": "Earlier interaction tail:\n" + summary}]
            + messages[-limit:]
        )

    def _run_episode(
        self,
        task: SelectedTask,
        harness: HarnessSpec,
        run_dir: Path,
        run_name: str,
        rollout: int,
        reflection_memory: str,
    ) -> EpisodeRecord:
        seed = int(self.config["seed"]) + rollout
        digest = hashlib.sha256(
            f"{run_name}:{task.name}:{rollout}:{harness.version_id}".encode()
        ).hexdigest()[:8]
        run_id = f"{task.name[:40]}__r{rollout}__{digest}"
        episode_dir = run_dir / "trials" / run_id
        activation_dir = episode_dir / "activations"
        model = get_model(
            self.model["id"],
            self.model.get("revision"),
            self.model.get("device", "cuda"),
            self.model.get("dtype", "bfloat16"),
            self.layers,
        )
        env = self._make_environment(task)
        calls: list[dict[str, Any]] = []
        raw_steps: list[dict[str, Any]] = []
        steps: list[AgentStep] = []
        messages = [
            {
                "role": "system",
                "content": self._system_prompt(harness, reflection_memory),
            }
        ]
        final_reward = 0.0
        success = False
        try:
            observations, infos = env.reset()
            observation = str(observations[0])
            admissible = [str(action) for action in infos["admissible_commands"][0]]
            messages.append(
                {
                    "role": "user",
                    "content": self._observation(observation, admissible, harness),
                }
            )
            harness_steps = int(
                harness.parameter(
                    HarnessModule.AGENT_LOOP,
                    "max_steps",
                    int(self.agent.get("max_steps", 30)),
                )
            )
            max_steps = min(int(self.agent.get("max_steps", 30)), harness_steps)
            for index in range(max_steps):
                call = model.generate(
                    messages,
                    activation_dir / f"call-{index:03d}.npz",
                    int(self.agent.get("max_new_tokens", 256)),
                    float(self.agent.get("temperature", 0.0)),
                    float(self.agent.get("top_p", 0.95)),
                    bool(self.agent.get("thinking", True)),
                    seed + index,
                    max_saved_tokens=int(
                        self.config.get("activation_capture", {}).get(
                            "max_saved_tokens_per_call", 8
                        )
                    ),
                    capture_all_tokens=bool(
                        self.config.get("activation_capture", {}).get(
                            "capture_all_tokens", False
                        )
                    ),
                    # Evolution uses the separately captured diagnosis/proposal
                    # activations. Action rollouts only need text trajectories.
                    record_activations=False,
                )
                calls.append(call)
                messages.append({"role": "assistant", "content": call["text"]})
                try:
                    value = _extract_json(call["text"])
                    action = str(value.get("action", "")).strip()
                    reflection = str(value.get("reflection", "")).strip()
                except ValueError as exc:
                    action = ""
                    reflection = ""
                    observation = f"Invalid model response: {exc}"
                if action not in admissible:
                    observation = f"Invalid action {action!r}. Choose exactly one supplied action."
                    reward = 0.0
                    done = False
                    won = False
                else:
                    observations, scores, dones, infos = env.step([action])
                    observation = str(observations[0])
                    admissible = [
                        str(candidate) for candidate in infos["admissible_commands"][0]
                    ]
                    reward = float(scores[0])
                    done = bool(dones[0])
                    won = bool(infos.get("won", [False])[0])
                    final_reward = reward
                    success = success or won
                raw_steps.append(
                    {
                        "index": index,
                        "reflection": reflection,
                        "action": action,
                        "observation": observation,
                        "reward": reward,
                        "done": done,
                        "won": won,
                        "activation_file": call["activation_file"],
                    }
                )
                steps.append(
                    AgentStep(
                        index=index,
                        model_call_id=f"{run_id}-call-{index}",
                        action=action,
                        observation=observation,
                        tool_name="alfworld_action",
                        tool_arguments={"action": action},
                        reward=reward,
                        done=done,
                    )
                )
                if done or won:
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": self._observation(observation, admissible, harness),
                    }
                )
                messages = self._trim_messages(messages, harness)
        finally:
            env.close()
        trace = {
            "schema_version": 1,
            "environment": "alfworld-text",
            "task": task.name,
            "game_file": str(task.path / "game.tw-pddl"),
            "model": self.model["id"],
            "model_revision": model.revision,
            "harness_version": harness.version_id,
            "component_hashes": harness.component_hashes(),
            "steps": raw_steps,
            "model_calls": calls,
            "messages": messages,
            "reflection_memory": reflection_memory,
        }
        trace_path = episode_dir / "agent_rsi_trace.json"
        _write_json(trace_path, trace)
        category = task.name.split("--", 1)[0]
        return EpisodeRecord(
            run_id=run_id,
            rollout_id=f"{task.name}-r{rollout}",
            task=TaskRef(
                dataset=self.dataset["id"],
                dataset_revision=str(self.dataset.get("revision", "0.4.2")),
                task_id=task.name,
                split=task.split,
                domain="alfworld",
                category=category,
            ),
            model_id=self.model["id"],
            model_revision=str(model.revision or "local"),
            tokenizer_revision=str(model.revision or "local"),
            harness_version=harness.version_id,
            seed=seed,
            temperature=float(self.agent.get("temperature", 0.0)),
            max_steps=int(self.agent.get("max_steps", 30)),
            success=success,
            reward=final_reward,
            steps=tuple(steps),
            reflection_text="\n".join(
                str(row.get("reflection", "")) for row in raw_steps
            ),
            token_boundaries={},
            activation_index=str(trace_path),
            verifier={
                "type": "alfworld_won",
                "won": success,
                "reward": final_reward,
                "game_file": str(task.path / "game.tw-pddl"),
            },
        )

    async def run_tasks(
        self,
        tasks: list[SelectedTask],
        harness: HarnessSpec,
        run_name: str,
        rollouts: int,
        reflection_memory: dict[str, str] | None = None,
    ) -> list[EpisodeRecord]:
        run_dir = self.output / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        harness.save(run_dir / "harness.json")
        records = []
        for task in tasks:
            for rollout in range(rollouts):
                record = self._run_episode(
                    task,
                    harness,
                    run_dir,
                    run_name,
                    rollout,
                    (reflection_memory or {}).get(task.name, ""),
                )
                records.append(record)
                _append_jsonl(run_dir / "episodes.jsonl", record.to_dict())
        _write_json(run_dir / "summary.json", self.summary(records, tasks, harness))
        return records

    def generate_reflection(
        self, record: EpisodeRecord, index: int
    ) -> tuple[str, dict[str, Any]]:
        model = get_model(
            self.model["id"],
            self.model.get("revision"),
            self.model.get("device", "cuda"),
            self.model.get("dtype", "bfloat16"),
            self.layers,
        )
        call = model.generate(
            [
                {
                    "role": "system",
                    "content": (
                        "Review a failed ALFWorld attempt. Identify the concrete action or "
                        "state-tracking mistake and give a short revised plan for the same "
                        "task. Return one JSON object with a string field reflection."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        record.to_dict(), ensure_ascii=False, default=str
                    )[-50000:],
                },
            ],
            self.output / "text-reflection" / "reflections" / f"{index:04d}.npz",
            max_new_tokens=512,
            temperature=0.0,
            top_p=1.0,
            thinking=bool(self.agent.get("thinking", True)),
            seed=int(self.config["seed"]) + index,
        )
        value = _extract_json(call["text"])
        reflection = str(value.get("reflection", "")).strip()
        if not reflection:
            raise ValueError("ALFWorld reflection was empty")
        return reflection, {"call": call, "raw": value}
