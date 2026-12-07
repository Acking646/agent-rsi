# Baseline integrations

The repository vendors the exact official implementations as Git submodules:

| Baseline | Official source | Pinned commit | Integration |
|---|---|---:|---|
| Text Reflection | [Reflexion](https://github.com/noahshinn/reflexion) | `218cf0ef1df84b05ce379dd4a8e47f17766733a0` | Native Harbor retry loop using the paper/repository's failure-reflection memory semantics |
| GEPA | [gepa-ai/gepa](https://github.com/gepa-ai/gepa) | `ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309` | Official `gepa.optimize` and `GEPAAdapter` |
| AutoSaddler | [microsoft/AutoSaddler](https://github.com/microsoft/AutoSaddler) | `bb0217ae9743e5e1bc3428458fd2d75be3f67894` | Official V2 `AutoSaddlerEngine` and `ComponentMapHarnessSpace` |

Initialize the pinned sources after cloning:

```bash
git submodule update --init --recursive
```

Install the optional baseline packages in the experiment environment:

```bash
uv pip install -r requirements-baselines.txt
```

All three methods use the same Qwen3 checkpoint, all 120 manifest-train tasks, fixed
task order, Harbor environment, official verifier, rollout record format, budget, and
five Harness modules. The fixed support batch is sampled from those same 120 tasks and
is not reported as held-out. They differ only in the authorized optimization behavior.

## Text Reflection

Text Reflection follows Reflexion's task-local retry design. It runs H0, asks the same
model to summarize a failed trajectory, and injects that reflection into one retry of
the same task. It does not create a new Harness version and its memory is not reused on
other tasks.

```bash
agent-rsi --config configs/formal_study.json text-reflection \
  --dataset-root data/modularrsi --domain tb \
  --out runs/text-reflection-tb --rollouts 3
```

## GEPA

The adapter maps the five modules to GEPA's native `dict[str, str]` candidate. Each
metric call runs Harbor and scores task success from its official verifier. Rich traces
contain agent commands, observations, model reflections, rewards, and verifier output.
GEPA's official Pareto selection, round-robin component mutation, validation tracking,
budget, persistence, and resume code remain unchanged.

```bash
agent-rsi --config configs/formal_study.json gepa \
  --dataset-root data/modularrsi --domain tb --out runs/gepa-tb \
  --max-metric-calls 400 --reflection-minibatch-size 3 \
  --validation-tasks 10 --rollouts 3
```

## AutoSaddler

The V2 scenario uses AutoSaddler's frozen-key component-map space. Its official engine
selects the train minibatch, diagnoses failures, applies structured component updates,
performs matched before/after acceptance, evaluates a fixed support alias batch, ranks
accepted candidates, records the event log, and enforces rollout/iteration budgets.
The aliases satisfy AutoSaddler's disjoint-ID contract while pointing to tasks already
in the 120-task paper-train set; they do not create a held-out split.
The project supplies the Harbor evaluator, evidence artifact builder, structured prompt
pack, and a Qwen3 `AgentProvider`.

```bash
agent-rsi --config configs/formal_study.json autosaddler \
  --dataset-root data/modularrsi --domain tb --out runs/autosaddler-tb \
  --max-rollouts 400 --max-iterations 3 --batch-size 10 \
  --validation-tasks 10 --rollouts 3
```

A full benchmark run requires Linux, Docker, the ModularRSI task checkout, and an NVIDIA
GPU large enough for the configured Qwen3 checkpoint. Local CPU checks validate candidate
round trips, prompt/result contracts, and the upstream optimizer engines without claiming
benchmark task completion.
