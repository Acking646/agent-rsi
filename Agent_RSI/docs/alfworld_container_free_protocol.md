# 无容器 ALFWorld 实验协议

## 当前结论

当前账号不能访问 Docker socket，服务器也没有可用的 Apptainer、Podman、rootless Docker 或用户命名空间，因此 Harbor、Terminal-Bench 和 SWE-bench 官方评分暂时不能运行。更换这些任务上的 Agent baseline 不能消除该限制，因为任务执行器和 verifier 仍需要隔离容器。

当前可执行主线改为 ALFWorld 0.4.2 的文本环境。它直接在 Python 进程中运行，不执行模型生成的 shell 命令，不需要 Docker。论文主张必须相应限定为文本具身任务上的 Harness 演化；Terminal-Bench 和 SWE-bench 只保留为取得容器权限后的外部验证，未运行前不得报告其分数。

## 协议

- 模型：本地 Qwen3-8B，读取指定层的 residual、attention 和 MLP 激活。
- 环境：ALFWorld 0.4.2 TextWorld 环境，动作必须来自每一步的 admissible actions。
- 演化集合：从官方 `train` split 按固定种子确定性选择 120 个任务，不再切成 80/20/20。
- 候选门控：原失败任务加固定 10-task support batch；support 不是 held-out 测试集。
- 外部测试：冻结 Harness 后在完整 `valid_unseen` 134 个任务上评价。
- baseline：ReAct、Reflexion 和 Harness-RSI 使用相同模型、任务顺序、步数与 rollout 预算。
- 判分：只采用 ALFWorld 环境返回的 `won`/reward，不用模型自报成功。

## 安装和数据

依赖和数据已经安装在 NFS 工作区，不占用系统盘：

```bash
cd Agent_RSI
../.venv-agent-rsi/bin/python -m pip install -e '.[alfworld]'
ALFWORLD_DATA=alfworld-data \
  ../.venv-agent-rsi/bin/alfworld-download --data-dir alfworld-data
```

## 运行

先做一个任务的短烟测：

```bash
CUDA_VISIBLE_DEVICES=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
MAX_TASKS=1 ROLLOUTS=1 MAX_STEPS=3 \
OUTPUT_DIR=runs/alfworld-smoke \
bash scripts/run_alfworld_pilot.sh
```

baseline 与演化：

```bash
../.venv-agent-rsi/bin/python -m rsi.alfworld_formal \
  --config configs/alfworld_study.json react \
  --split valid_unseen --out runs/alfworld-react

../.venv-agent-rsi/bin/python -m rsi.alfworld_formal \
  --config configs/alfworld_study.json reflexion \
  --split valid_unseen --out runs/alfworld-reflexion

../.venv-agent-rsi/bin/python -m rsi.alfworld_formal \
  --config configs/alfworld_study.json evolve \
  --max-tasks 120 --support-tasks 10 --generations 3 \
  --out runs/alfworld-evolve
```

长任务使用 `nohup`：

```bash
mkdir -p runs/logs
nohup env CUDA_VISIBLE_DEVICES=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  ../.venv-agent-rsi/bin/python -m rsi.alfworld_formal \
  --config configs/alfworld_study.json evolve \
  --max-tasks 120 --support-tasks 10 --generations 3 \
  --out runs/alfworld-evolve-001 \
  > runs/logs/alfworld-evolve-001.log 2>&1 &
echo $!
```

输出目录必须是新目录。先观察显存并选择空闲 GPU；不要机械照抄 GPU 编号。

## 输出与审计

每次运行保存 `summary.json`、`episodes.jsonl`、Harness 快照、环境轨迹和每次模型调用的 `.npz` 激活。演化运行另外保存候选评估、版本谱系和 active Harness。所有数据选择均记录确定性 digest。
