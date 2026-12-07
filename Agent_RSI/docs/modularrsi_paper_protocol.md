# ModularRSI 论文协议映射

`configs/formal_study.json` 的 `modularrsi-paper-v1` 是本仓库唯一正式 evolution 协议。

## 任务与调度

- 每个 domain 使用 manifest 中全部 120 个 `train` 任务。
- 不再把它们切成 80/20/20。
- `task_seed=0` 固定任务顺序。
- 运行 3 个 evolution epoch。
- batch size 为 10，每题 3 次 attempt，每 10 题反思一次。
- 固定 10-task support batch 来自同一组 120 题，只用于候选配对验证。
- support 分数不是 dev 或 held-out 泛化分数。

Pilot 是种子 2026 下的 30-task 确定性子集，只验证系统链路。机制 Probe 在全部 120 题采集完成后做任务级五折交叉验证；分析折不改变 evolution 任务集合。

## 指标

- `accuracy`：所有 task-attempt 的平均成功率。
- `pass_at_3`：三次 attempt 中至少一次成功的任务比例。
- `pass_all_3`：三次 attempt 全部成功的任务比例。
- `mean_steps`：每个 Agent rollout 的平均步数。

## 泛化评测

演化完成后冻结 Harness。泛化只在未参与 evolution 的外部 benchmark 上报告：

- Terminal-Bench 2.0 完整集合，由 Harbor 官方 verifier 评分；
- SWE-bench Verified 预注册 100-task 开发集合；
- 最终 SWE-bench Verified 完整 500 tasks，由官方 Docker evaluator 评分。

## 入口

```bash
python -m rsi --config configs/formal_study.json evolve \
  --dataset-root /data/ModularRSI_2000_Instances \
  --domain tb --out runs/paper-tb-tools \
  --generations 3 --candidates 3 --validation-tasks 10 \
  --locked-module tool_use
```

GEPA、AutoSaddler 和 Text Reflection 使用相同的 120 个任务、任务顺序、模型、attempt 数和 verifier 预算。任何内部 support 评价都不能写成 held-out 结果。
