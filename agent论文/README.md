# Agent_RSI 论文库

更新：2026-12-02。**65 篇研究论文，每篇一个物理位置；另有 1 份自己的方案 PDF。**

- [逐篇导读：讲什么、方法、对方案的帮助与边界](<论文导读与Agent_RSI方案映射_2026-12-02.md>)
- [自己的研究方案 PDF](<00_研究方案/Agent_RSI方法实现.pdf>) · [可编辑 DOCX](<00_研究方案/Agent_RSI方法实现.docx>)
- [文件移动、版本选择与 SHA-256 记录](<整理记录_2026-12-02.json>)

## 怎么摆、怎么找

按**论文主要研究问题**归类，不按下载来源、会议或阅读优先级归档。文件夹编号是稳定的主题顺序，不是强制阅读顺序。
同一论文涉及多个主题时，通过本索引或导读查找，不另复制一份。`00_研究方案` 只放自己的方案，不再维护嵌套“相关论文”库。
P0＝当前主实验优先读；P1＝用到模块再精读；P2＝背景或后续扩展。跨主题优先级在索引中标注，不建立存放重复 PDF 的“必读”文件夹。

| 目录 | 论文数 | 在方案中的用途 |
|---|---:|---|
| [00_研究方案](<00_研究方案/>) | 不计入论文数 | 自己的 PDF / DOCX 方案 |
| [01_Harness与持久修复](<01_Harness与持久修复/>) | 13 | 系统更新空间、候选生成与验收；直接竞争基线 |
| [02_失败归因与信用分配](<02_失败归因与信用分配/>) | 7 | 根因标签、诊断表示、步骤信用与修复依据 |
| [03_内部状态与因果机制](<03_内部状态与因果机制/>) | 13 | 反思忠实性、Probe、patching、干预规范与负对照 |
| [04_SAE与特征分析](<04_SAE与特征分析/>) | 4 | 候选特征发现与解释工具；按需深入 |
| [05_轨迹技能与记忆](<05_轨迹技能与记忆/>) | 7 | 经验提炼、技能修订、调用条件与副作用 |
| [06_RSI基础与开放式演化](<06_RSI基础与开放式演化/>) | 10 | 早期自改进、开放式搜索、环境与递归边界 |
| [07_Harness内化与权重更新](<07_Harness内化与权重更新/>) | 3 | 外部控制向权重迁移；与冻结权重主线分开 |
| [08_泛化与持续学习](<08_泛化与持续学习/>) | 3 | 原题修复、迁移、遗忘、误演化与成本 |
| [09_综述](<09_综述/>) | 1 | 全局定位与背景写作 |
| [10_多语言与语言机制](<10_多语言与语言机制/>) | 4 | 语言控制与旁支问题，暂不扩展主线 |

## 先读这 10 篇

| 顺序 | 论文 | 先解决的问题 |
|---|---|---|
| 1 | [01. ModularRSI](<01_Harness与持久修复/ModularRSI - Modular and Generalizable Recursive Harness Self-Improvement.pdf>) | 固定五模块和演化协议 |
| 2 | [02. AutoSaddler](<01_Harness与持久修复/AutoSaddler - Automatic Harness Optimization with Durable Updates from Agent Execution Traces.pdf>) | 强系统基线与泛化门控 |
| 3 | [14. A Mechanistic Study of Automated Failure Attribution](<02_失败归因与信用分配/A Mechanistic Study of Automated Failure Attribution in LLM-based Agentic Systems.pdf>) | 最接近的归因读出与干预工作 |
| 4 | [04. RESKILL](<01_Harness与持久修复/RESKILL - Explicit Failure Attribution and Structured Repair for Interactive Language Agents.pdf>) | 把归因连接到修复 |
| 5 | [21. State over Tokens](<03_内部状态与因果机制/State over Tokens - Characterizing the Role of Reasoning Tokens in Large Language Models.pdf>) | 区分 Token、激活与跨调用工件 |
| 6 | [28. Sequential Activation Patching](<03_内部状态与因果机制/Mechanistic Interpretability of Chain-of-Thought Reasoning via Sequential Activation Patching.pdf>) | 连续 Token 干预 |
| 7 | [29. Activation Patching Best Practices](<03_内部状态与因果机制/Towards Best Practices of Activation Patching in Language Models - Metrics and Methods.pdf>) | 固定 patching 对照和指标 |
| 8 | [27. Hidden Error Awareness](<03_内部状态与因果机制/Hidden Error Awareness in Chain-of-Thought Reasoning - The Signal Is Diagnostic, Not Causal.pdf>) | 避免把 Probe 信号当因果 |
| 9 | [03. GEPA](<01_Harness与持久修复/GEPA - Reflective Prompt Evolution Can Outperform Reinforcement Learning.pdf>) | 建立纯文本优化基线 |
| 10 | [58. Self-Evolving Agents Can Repair Failures but Struggle to Generalize](<08_泛化与持续学习/Self-Evolving Agents Can Repair Failures but Struggle to Generalize from Them.pdf>) | 分开评估原题修复与未见任务泛化 |

## 完整目录

编号与逐篇导读一致；点击题名打开唯一保留的 PDF。

### 01_Harness与持久修复（13 篇）

系统更新空间、候选生成与验收；直接竞争基线。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 01 | [ModularRSI](<01_Harness与持久修复/ModularRSI - Modular and Generalizable Recursive Harness Self-Improvement.pdf>) | P0 |
| 02 | [AutoSaddler](<01_Harness与持久修复/AutoSaddler - Automatic Harness Optimization with Durable Updates from Agent Execution Traces.pdf>) | P0 |
| 03 | [GEPA](<01_Harness与持久修复/GEPA - Reflective Prompt Evolution Can Outperform Reinforcement Learning.pdf>) | P0 |
| 04 | [RESKILL](<01_Harness与持久修复/RESKILL - Explicit Failure Attribution and Structured Repair for Interactive Language Agents.pdf>) | P0 |
| 05 | [Evo-Harness](<01_Harness与持久修复/EVO-HARNESS Context-to-Harness Skill Compilation for Self-Evolving Agents.pdf>) | P1 |
| 06 | [RRSI](<01_Harness与持久修复/RRSI - Regularized Recursive Self-Improvement of Agent Harnesses.pdf>) | P1 |
| 07 | [GUI-HARVEST](<01_Harness与持久修复/GUI-HARVEST - Self-Improving GUI Agents through Evidence-Driven Harness Evolution.pdf>) | P1 |
| 08 | [Learning from Research / ScholarEvolve](<01_Harness与持久修复/Learning from Research - Toward Lifelong Agent Harness Evolution.pdf>) | P2 |
| 09 | [AEL](<01_Harness与持久修复/AEL - Evolving Agent Harness in Open-Ended Environments.pdf>) | P1 |
| 10 | [Living-Harness](<01_Harness与持久修复/Living-Harness Is an Interactive-Agent Evolver.pdf>) | P1 |
| 11 | [LongHarness](<01_Harness与持久修复/LongHarness - Advancing Agentic Reasoning over 100M-Token Corpora via Stateful Evidence Management.pdf>) | P2 |
| 12 | [Context Language Models](<01_Harness与持久修复/Context Language Models.pdf>) | P1 |
| 13 | [Harness Updating Is Not Harness Benefit](<01_Harness与持久修复/Harness Updating Is Not Harness Benefit - Disentangling Evolution Capabilities in Self-Evolving LLM Agents.pdf>) | P1 |

### 02_失败归因与信用分配（7 篇）

根因标签、诊断表示、步骤信用与修复依据。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 14 | [A Mechanistic Study of Automated Failure Attribution](<02_失败归因与信用分配/A Mechanistic Study of Automated Failure Attribution in LLM-based Agentic Systems.pdf>) | P0 |
| 15 | [ReCast](<02_失败归因与信用分配/ReCast - Attribution-Oriented Step Representation Learning for LLM-Based Agent Systems.pdf>) | P1 |
| 16 | [AgentRx](<02_失败归因与信用分配/AgentRx - Diagnosing AI Agent Failures from Execution Trajectories.pdf>) | P1 |
| 17 | [Executable Prefix Values](<02_失败归因与信用分配/Executable Prefix Values for Locating Agent Failures.pdf>) | P1 |
| 18 | [Who&When Pro](<02_失败归因与信用分配/Who and When Pro - Can LLMs Really Attribute Failures in AI Agents.pdf>) | P1 |
| 19 | [MAST](<02_失败归因与信用分配/Why Do Multi-Agent LLM Systems Fail - MAST.pdf>) | P1 |
| 20 | [My FAULT](<02_失败归因与信用分配/My Fault - Self-Diagnosis as Credit Assignment in Self-Evolving Agentic Reinforcement Learning.pdf>) | P1 |

### 03_内部状态与因果机制（13 篇）

反思忠实性、Probe、patching、干预规范与负对照。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 21 | [State over Tokens](<03_内部状态与因果机制/State over Tokens - Characterizing the Role of Reasoning Tokens in Large Language Models.pdf>) | P0 |
| 22 | [Turpin: Unfaithful CoT](<03_内部状态与因果机制/Turpin_Unfaithful_CoT_2305.04388.pdf>) | P1 |
| 23 | [Reasoning Models Don't Always Say What They Think](<03_内部状态与因果机制/Reasoning_Models_Dont_Always_Say_2505.05410.pdf>) | P1 |
| 24 | [Thought Anchors](<03_内部状态与因果机制/Thought_Anchors_2506.19143.pdf>) | P1 |
| 25 | [When CoT Fails](<03_内部状态与因果机制/When_CoT_Fails_2604.23351.pdf>) | P1 |
| 26 | [From Latent Signals to Reflection Behavior](<03_内部状态与因果机制/From Latent Signals to Reflection Behavior - Tracing Meta-Cognitive Activation Trajectory in R1-Style LLMs.pdf>) | P1 |
| 27 | [Hidden Error Awareness](<03_内部状态与因果机制/Hidden Error Awareness in Chain-of-Thought Reasoning - The Signal Is Diagnostic, Not Causal.pdf>) | P0 |
| 28 | [Sequential Activation Patching](<03_内部状态与因果机制/Mechanistic Interpretability of Chain-of-Thought Reasoning via Sequential Activation Patching.pdf>) | P0 |
| 29 | [Activation Patching Best Practices](<03_内部状态与因果机制/Towards Best Practices of Activation Patching in Language Models - Metrics and Methods.pdf>) | P0 |
| 30 | [The Curse of Multiple Mediators](<03_内部状态与因果机制/The Curse of Multiple Mediators - Hidden Interaction Effects in Activation Patching.pdf>) | P1 |
| 31 | [Subspace Interpretability Illusion](<03_内部状态与因果机制/Is This the Subspace You Are Looking For - An Interpretability Illusion for Subspace Activation Patching.pdf>) | P1 |
| 32 | [Triggering CoT via Latent Feature Interventions](<03_内部状态与因果机制/Triggering Chain-of-Thought via Latent Feature Interventions in Large Language Models.pdf>) | P1 |
| 33 | [ROME](<03_内部状态与因果机制/ROME_Locating_Editing_Factual_Associations_2202.05262.pdf>) | P2 |

### 04_SAE与特征分析（4 篇）

候选特征发现与解释工具；按需深入。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 34 | [Sparse Autoencoders Find Highly Interpretable Features](<04_SAE与特征分析/Sparse_Autoencoders_Interpretable_Features_2309.08600.pdf>) | P1 |
| 35 | [Scaling and Evaluating Sparse Autoencoders](<04_SAE与特征分析/Scaling_Evaluating_SAEs_2406.04093.pdf>) | P1 |
| 36 | [Do SAEs Identify Reasoning Features?](<04_SAE与特征分析/Do_SAEs_Identify_Reasoning_Features_2601.05679.pdf>) | P1 |
| 37 | [Step-Level Sparse Autoencoder / SSAE](<04_SAE与特征分析/Step_Level_Sparse_Autoencoder_2603.03031.pdf>) | P1 |

### 05_轨迹技能与记忆（7 篇）

经验提炼、技能修订、调用条件与副作用。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 38 | [ReasoningBank](<05_轨迹技能与记忆/ReasoningBank - Scaling Agent Self-Evolving with Reasoning Memory.pdf>) | P1 |
| 39 | [SkillForge](<05_轨迹技能与记忆/SkillForge - Learning from Success-Failure Boundaries for Consistent Long-Horizon Agents.pdf>) | P1 |
| 40 | [SKILLREVISE](<05_轨迹技能与记忆/SKILLREVISE - Improving LLM-Authored Agent Skills via Trace-Conditioned Skill Revision.pdf>) | P1 |
| 41 | [When Not to Imitate / BASM](<05_轨迹技能与记忆/When Not to Imitate - Boundary-Aware Skill Memory for Reliable Tool-Use LLM Agents.pdf>) | P1 |
| 42 | [Agent Skills Can Be Harmful](<05_轨迹技能与记忆/Agent Skills Can Be Harmful - An Empirical Study of Skill-Induced Failures in LLM Agents.pdf>) | P1 |
| 43 | [Failure Makes the Agent Stronger](<05_轨迹技能与记忆/Failure makes the agent stronger Enhancing Accuracy through Structured Reflection for Reliable Tool Interactions.pdf>) | P1 |
| 44 | [MemGen](<05_轨迹技能与记忆/MemGen - Weaving Generative Latent Memory for Self-Evolving Agents.pdf>) | P2 |

### 06_RSI基础与开放式演化（10 篇）

早期自改进、开放式搜索、环境与递归边界。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 45 | [Self-Refine](<06_RSI基础与开放式演化/Self_Refine_2303.17651.pdf>) | P2 |
| 46 | [Reflexion](<06_RSI基础与开放式演化/Reflexion_2303.11366.pdf>) | P1 |
| 47 | [RISE / Recursive Introspection](<06_RSI基础与开放式演化/RISE_Recursive_Introspection_2407.18219.pdf>) | P1 |
| 48 | [Voyager](<06_RSI基础与开放式演化/Voyager_2305.16291.pdf>) | P2 |
| 49 | [Gödel Agent](<06_RSI基础与开放式演化/Godel_Agent_2410.04444.pdf>) | P2 |
| 50 | [Darwin Gödel Machine / DGM](<06_RSI基础与开放式演化/DARWIN GÖDEL MACHINE OPEN-ENDED EVOLUTION OF SELF-IMPROVING AGENTS.pdf>) | P1 |
| 51 | [RSI-Env](<06_RSI基础与开放式演化/RSI-Env - An Open-Ended Environment for Recursive Self-Improvement of Agents.pdf>) | P1 |
| 52 | [RSIBench-Data](<06_RSI基础与开放式演化/RSIBench-Data - Benchmarking Data-Centric Research for Recursive Self-Improvement.pdf>) | P2 |
| 53 | [MetaExp](<06_RSI基础与开放式演化/MetaExp - Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling.pdf>) | P1 |
| 54 | [False Frontiers](<06_RSI基础与开放式演化/False Frontiers - Diagnosing and Mitigating Co-Cheating in Self-Evolving Search Agents.pdf>) | P1 |

### 07_Harness内化与权重更新（3 篇）

外部控制向权重迁移；与冻结权重主线分开。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 55 | [Harness Annealing / HAT](<07_Harness内化与权重更新/Harness Annealing - Learning to Act with Less External Control.pdf>) | P2 |
| 56 | [Harness-Zero](<07_Harness内化与权重更新/Harness_Zero_2609.24974.pdf>) | P2 |
| 57 | [BaseRSI](<07_Harness内化与权重更新/BaseRSI_2611.24578.pdf>) | P2 |

### 08_泛化与持续学习（3 篇）

原题修复、迁移、遗忘、误演化与成本。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 58 | [Self-Evolving Agents Can Repair Failures but Struggle to Generalize](<08_泛化与持续学习/Self-Evolving Agents Can Repair Failures but Struggle to Generalize from Them.pdf>) | P0 |
| 59 | [Are Self-Evolving Agents Continual Learners?](<08_泛化与持续学习/Are Self-Evolving Agents Continual Learners.pdf>) | P1 |
| 60 | [Your Agent May Misevolve](<08_泛化与持续学习/Your Agent May Misevolve - Emergent Risks in Self-Evolving LLM Agents.pdf>) | P1 |

### 09_综述（1 篇）

全局定位与背景写作。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 61 | [A Survey of Self-Evolving Agents](<09_综述/A Survey of Self-Evolving Agents.pdf>) | P2 |

### 10_多语言与语言机制（4 篇）

语言控制与旁支问题，暂不扩展主线。

| 编号 | 论文 | 阅读级别 |
|---|---|---|
| 62 | [How Do Large Language Models Handle Multilingualism?](<10_多语言与语言机制/How do large language models handle multilingualism.pdf>) | P2 |
| 63 | [CRANE](<10_多语言与语言机制/Le和Li - 2026 - CRANE Causal relevance analysis of language-specific neurons in multilingual large language models.pdf>) | P2 |
| 64 | [MAPO](<10_多语言与语言机制/MAPO_ Advancing Multilingual Reasoning__through Multilingual-Alignment-as-Preference Optimization.pdf>) | P2 |
| 65 | [Evidence from Formal Logical Reasoning…](<10_多语言与语言机制/kean-et-al-2026-evidence-from-formal-logical-reasoning-reveals-that-the-language-of-thought-is-not-natural-language.pdf>) | P2 |

## 版本与去重规则

- 4 份字节完全相同的副本已移出：GEPA、Darwin Gödel Machine、Activation Patching Best Practices、ReasoningBank。
- State over Tokens 保留正式发表版；My FAULT 保留便于阅读的无行号具名作者版。另两版移出备份，不宣称不同版本内容完全一致。
- `s42256-026-01303-y.pdf` 改成 State over Tokens 的可读标题；`RSI-Bench.pdf` 改为实际论文 RSIBench-Data，避免误判。
- 新论文先比较标题、作者和 arXiv/DOI，再核对文件哈希；同研究换版时更新原位置，不在另一主题下再放副本。
- 本次备份位于仓库外：`D:\jhli-paper-backups\20261202_145411`。仅用于恢复和版本核对，不作为第二套阅读库。

## 待获取论文（无本地 PDF，不计入 65 篇）

以下来自旧索引，仅保留线索；本次未核查页面、录用状态或审稿分数，也未把它们计入本地论文。OpenReview ID 可用于检索：

| 论文 | OpenReview ID |
|---|---|
| Counterfactual Supervision for Credit Assignment in Language Model Agents | `QzGGstYqbH` |
| Self-Improvement Needs Attribution: Dependency-Aware Causal Memory for Long-Horizon Mobile GUI Agents | `nBLZ51xxGn` |
| Information-Constrained Memory Evolution | `6co6OsqoT3` |

旧索引原文（含旧标注）已存入仓库外备份，不再与新索引并行维护。
