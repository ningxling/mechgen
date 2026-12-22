# MechGen：从反应到中间状态图的机理生成研究

## MechGen v1.0 正式研究版（已完成交付）

> **冻结版本**：`G2.6 ep2.0` + `F0_v2` + `adaptive_v3 / choice_v3`（完整体系、闭壳层、无映射自由模式）。
> - **192 题一次性封存验收（客观指标）**：标准到达 **`372 / 384`（`96.88%`）**、紧预算首达/推荐 **`371 / 384`（`96.61%`）**、双中/单中/双失 **`185 / 2 / 5`**、独立路径重放 **`540 / 540`**、峰值内存 `923 MiB`、零超时。
> - **v1.0 最终采信评审结果（Codex AI 评审，如实署名非人工）**：推荐可接受 **`336 / 384`（`87.50%`）**（95% CI `[82.81%, 91.93%]`），首达 `314 / 384`（`81.77%`），`adaptive_v3` 净增 `+5.73` 个百分点（成对 bootstrap 95% CI `[2.86%, 9.11%]`）；外部人工盲评已豁免，匿名卡组与零 `torch` 计分工具保留备查。
> - **独立运行包与验证**：`mechgen-v1 1.0.0`（内置 `g26_ep2.0.pt` 权重），静态隔离扫描 `0 / 31` 命中、3 个授权排演例与冻结 `eval_final_v3.py` 逐字对齐、临时隔离虚拟环境中 6 个新开发例 E2E 及 6 项防篡改测试全部通过。
> - **关键导航**：[交付目录总览](MechGen_v1_research/README.md) · [正式研究报告](MechGen_v1_research/reports/MechGen_v1.0_正式研究报告.md) · [版本摘要](MechGen_v1_research/RELEASE_SUMMARY.md) · [训练数据审计（羧酸酰胺化与肼类）](MechGen_v1_research/data_audit/训练数据审计_羧酸酰胺化与肼类.md) · [评审状态与计分说明](MechGen_v1_research/review_stats/盲评状态与计分说明.md) · [独立运行包](MechGen_v1_research/runtime/README.md)

---

> **以下为仓库早期 P0–P3 历史研究阶段记录与评审入口（原样保留供决策追溯）。**
>
> 给定“反应物 + 条件 + 最终产物”，项目探索的是 `state → Δ → next_state` 的中间状态图，而不是直接让端到端模型画箭头。机理中的箭头/电子记账属于后续独立阶段。

## 给外部评审者

请先读：

1. **[项目阶段、证据与当前问题](docs/PROJECT_STATUS.md)** —— 一页看清项目怎么走到今天、结论边界在哪里；
2. **[建议征求与具体问题](docs/REQUEST_FOR_COMMENTS.md)** —— 我们最希望讨论哪些选择，以及怎样给一个可证伪的建议；
3. **[文档导航](docs/README.md)** 与 **[数据/证据导航](data/README.md)** —— 找到原始报告、复现实验和证据包。

也可以直接通过 **[Issue 研究建议模板](https://github.com/ningxling/mechgen/issues/new/choose)** 提出意见。

**当前尤其需要建议的是：** 在候选可达性、full-Δ 联合表示、困难候选训练、有限池的多样性，以及目标引导搜索之间，应该如何安排优先级，而不是继续给某个局部错误无限加补丁。

> **For scientific reviewers:** We are studying state-graph generation rather than direct arrow generation. We have measured both a candidate-proposal bottleneck and a specific full-Δ selection failure. We welcome concrete criticism, counterexamples, and small falsifiable experiments — not claims that a larger model alone will solve mechanism generation.

## 项目正在遵守的边界

- **单步 `next_state.signature()` 入池 ≠ 完整机理路径成立**，更不等于电子箭头已经正确；
- 合法执行 `apply_checked` 也不自动等于化学机理合理；
- 运行时不向生成器注入 gold 下一中间态；gold 用于标注、生成后的评价和错误分析；
- 不能用 canonical SMILES 把不同的 next-state graph signature 合并；
- raw-prefix、completed Δ、合法化、候选池规模和实际计算成本要分别报告；
- 不把固定缓存、在线重生成、不同去重/生成源的结果简单串成“模型分数一路提升”。

## 项目走过的主要阶段

这是一张**阅读导航**，而不是笼统的完成度承诺。详细证据见[项目状态总览](docs/PROJECT_STATUS.md)。

| 阶段 | 核心工作与结果 | 关键文件 |
|---|---|---|
| P0 / P1：表示与执行 | 显式 H 的全原子图、原子级 Δ、状态执行与检查；建立可信的状态转移基础。 | [P0完成报告](docs/P0完成报告.md) · [P1完成报告](docs/P1完成报告.md) |
| P2：数据与独立评测协议 | FlowER 链/步骤清洗、H 等价归一、反应指纹防泄漏切分、独立 benchmark 协议。报告了约 **291,350 条链 / 2,550,312 步**的数据管线结果，但首版 P3 仅采用 original 基元步，不把 bridge 混入默认训练目标。 | [P2完成报告](docs/P2完成报告.md) · [独立benchmark协议](docs/P2阶段6_独立benchmark协议.md) · [用户决策记录](docs/P3用户决策记录.md) |
| P3 初始训练与固定缓存基线 | 得到 epoch2 checkpoint；约 45% 的固定缓存 next-state proposal recall，首步、新增键和多键生成仍是明显瓶颈。 | [P3覆盖率诊断](docs/P3覆盖率诊断.md) · [固定128最终报告](docs/P3_full128最终报告.md) |
| 候选治理与 Coverage 探索 | 修复“canonical SMILES 误合并不同 Kekulé signature”的去重问题；研究 prefix/完整 Δ 的配对选择、可训练 CoverageRanker 原型及多样化的 A/B。没有把所有负结果解释为“再训练大一些就好了”。 | [CoverageRanker进展](docs/CoverageRanker进展报告.md) · [P3覆盖率诊断](docs/P3覆盖率诊断.md) |
| Lite-0：同 completed 源的全量配对验证 | 在 **41,745 个 val 步骤**上，mean 为 **62.08%**，原 Ranker 先打分再合法化为 **67.26%**；同时发现 `bond_changes=3` 净减少 **108** 个命中，不能笼统称为普遍改善。 | [全量val报告](docs/Lite0全量val分片验证报告.md) |
| 当前问题定位与尾池实验 | 对其中 **118 个三键退化样本**逐一追踪：目标合法 Δ 本来就生成了，但 Ranker 把它排到 final-pool 外。增加可选的 `mean_tail_guard`，在该组追踪中保留了全部目标；**新策略尚未全量验收，未设为默认**。 | [三键退化方案](docs/P3三键退化诊断与尾池保护方案.md) · [证据包](data/p3_bond3_tail_evidence.zip) |
| 下一阶段设计：full-Δ 联合表示与困难候选训练 | 计划补入原子、键端点、旧→新键阶及补偿变化，并以合法、同源的困难候选训练排序。**目前只有设计，尚未实现或训练新的联合 head。** | [设计文档](<docs/P3 FullDelta联合表示与困难候选训练设计.md>) |
| P4 / P5 | 多步搜索、目标可达性、终止、回退与电子箭头仍未完成相应验收。 | [待办与遗留](docs/待办与遗留.md) |

## 当前真正未解决的问题

| 问题 | 目前证据与限制 |
|---|---|
| **候选可达性** | 固定缓存已经暴露 prefix/top-edit 截断和新键生成覆盖不足；全量失败中“目标根本没生成”与“生成但被低分淘汰”的比例，仍需要系统分解。 |
| **full-Δ 联合表示** | 原 Ranker 主要使用触碰原子的均值与规模统计，键端点—新键阶—原子补偿的联合关系表达不足。118 个三键退化案例是这个层的直接反例，不代表全部失败根因。 |
| **监督目标与多路径** | “非标注 next-state 的合法候选”不必是化学不合理路径。下一步排序模型如何不把其他合理机理一概压掉，仍需回答。 |
| **从局部指标到完整路径** | 单步入池改善，可能因新选择改变后续状态分布而失效。需要短程 on-policy 回放、目标可达性、搜索/回退和最终机理验收。 |
| **数据/动作支持范围** | 首版动作主要为键级、电荷、自由基；原子增删、手性与 E/Z 等在 FlowER 训练覆盖不足，显式保留但不声称解决。FlowER 没有独立条件元数据，缺失标为 unknown，不能解释成无条件。 |
| **避免无限补丁** | 尾池可以保住某些已有合法状态，但不是普适评分修复。继续调 K、叠加前缀分支或训练大 scorer，都必须经过失败位置分解和独立对照。 |

## 仓库怎么读

```text
MechGen_v1_research/  v1.0 正式研究版交付目录（报告、数据审计、计分工具、独立运行包与 SHA256SUMS.txt）
mechgen/              产品代码：Graph/Delta/apply_checked、Encoder、Proposer、Ranker、CB适配等
probes/               复现探针、审计、配对评估；入口见 probes/README.md
docs/                 设计、验收与阶段报告；先读 docs/README.md 的导航
  archive/            被取代的旧设计和旧说明（保留决策演进）
data/                 小型、经验证的结果/模型/证据包；哪些保留、哪些需重建见 data/README.md
reference/            外部参考源码，不是本项目已经实现的机理结果
tools/                检查点、任务记录等辅助工具
```

### 先从哪一个文件审阅？

- 化学表示和数据约束：[`mechgen/core.py`](mechgen/core.py) 与 [设计文档V2](docs/设计文档V2.md)；
- 候选排序的实际接口：[`mechgen/p3/ranker.py`](mechgen/p3/ranker.py) 与 [`coverage_beam.py`](mechgen/p3/coverage_beam.py)；
- 排名为什么出问题：[118 例追踪方案](docs/P3三键退化诊断与尾池保护方案.md) 及其逐条记录证据包；
- 新联合 head 是否值得训练：先审阅 [联合表示与困难候选训练设计](<docs/P3 FullDelta联合表示与困难候选训练设计.md>)；
- 结果、成本与内存如何审计：[`probes/`](probes/README.md) 和 [全量val执行与内存规范](docs/Lite0全量val执行与内存规范.md)。

## 通过反馈希望解决什么

我们不希望只收到“再训练大一点”或“再换个 loss”的泛化建议。更有帮助的是：

- 建议中的假设是什么，适用哪一类反应/编辑？
- 是给候选生成器、full-Δ 表示、训练数据，还是搜索目标改？为什么优先级在这里？
- 怎样用一个不大的、能证伪的实验验证？应该额外看哪些失败组或替代路径？
- 如果建议无效，最可能牺牲的是新键覆盖、少见化学类型、候选多样性、终止判断，还是实际推理成本？

详见 **[建议征求文档](docs/REQUEST_FOR_COMMENTS.md)**。

## 复现与数据

- 本地自检入口（依赖已配置的原研发环境）：

```bash
python -X utf8 mechgen/selftest.py
python -X utf8 mechgen/selftest_p1.py
python -X utf8 mechgen/selftest_apply.py
```

- 本次已从**项目目录之外**执行上述三个入口，结果为 **26 PASS / 26**、**33 PASS / 33**、**39 PASS / 39**；尾池真实集成测试也通过。它与刚写入的入口记录见 [实测结果 JSON](data/reproducibility_entrypoint_checks.json)。这证明的是当前入口、路径与该样例的检查，**不代表重新跑过全部 P0–P2 数据集回归或已经解决化学机理生成**。
- 全量 P3 评测、流式处理、worker 内存与 resume 请读 [全量val执行与内存规范](docs/Lite0全量val执行与内存规范.md)。
- **大型原始/派生训练缓存不随此导航就一并入库**；已追踪的小型报告和核验过的 archive 见 [数据导航](data/README.md)。

## 历史记录

旧首页保留为 [P1 阶段的旧入口](docs/archive/README_P1阶段旧入口.md)。它反映当时“P1 已完成、P2/P3 未开始”的状态，不能代替当前阶段导航。

旧设计、审计和当时的负结果继续保存在 `docs/` 与 `docs/archive/`。本项目选择保留这些记录，包括不支持泛化提升的 A/B 和已有失败，不把历史改写成一条没有试错的路线。

## 项目边界与许可访问

当前仓库已**公开**，用于学术评审、导师指导与协作提 PR（提交流程与目录冻结边界见 [CONTRIBUTING.md](CONTRIBUTING.md)）。本仓库**暂未附加开源协议**，公开可见不构成对第三方参考实现或衍生数据集的再分发授权。
