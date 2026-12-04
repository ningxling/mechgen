# MechGen 文档导航

## 新读者从这里开始

| 目的 | 建议入口 |
|---|---|
| 用一页理解项目目标、阶段演进与未解问题 | **[PROJECT_STATUS.md](PROJECT_STATUS.md)** |
| 给我们一个可落地的建议或最小反例 | **[REQUEST_FOR_COMMENTS.md](REQUEST_FOR_COMMENTS.md)** |
| 外部评审：模型未接入原子对应、零学习基线与止损建议 | [外部评审_目标对应未接入与止损建议.md](外部评审_目标对应未接入与止损建议.md) |
| 哪些是预测、探针和数据证据 | [probes/README.md](../probes/README.md) |
| 哪些模型/结果在仓库，哪些缓存需要重建 | [data/README.md](../data/README.md) |
| 环境、依赖与结果复现边界 | [复现说明](REPRODUCIBILITY.md) |

**导航原则**：保留历史文件和当时的证据，不把旧结果改写为今天的新模型优越性。

请让每一项结论都带上：

```text
数据口径 / split
候选来源（固定缓存、在线生成还是新 completed 源）
生成与去重方式
预算（beam、top-edits、max_actions、pool cap）
评价层级（单步入池 / hit@k / 多步路径 / 箭头 / 化学判断）
```

同样是“覆盖率”，固定 clean-cache、raw-mean 重生成、轻量 stride 探针与全量 val，并非同一实验协议。当前全量 val 的 mean 62.08% / Ranker 67.26% 与固定缓存 test 的 44.92%，**不能简单当作同协议提升曲线**。

## 一、项目边界、化学表示与基础执行

| 文件 | 内容与边界 |
|---|---|
| [设计文档V2.md](设计文档V2.md) | 项目的中间状态表示与化学表示约定。 |
| [P0完成报告.md](P0完成报告.md) | Graph/Delta、分子表示与最初验收；同时包含当时暴露的数据问题与未覆盖体系。 |
| [P1完成报告.md](P1完成报告.md) | 原子级 Δ 的状态转移/执行验收及箭头语义边界。 |
| [P0P1审计报告.md](P0P1审计报告.md) | 对抗性审计背景；静态测试数并不自动意味着当前每段代码都已重跑全部历史回归。 |
| [项目纪律.md](项目纪律.md) | 阶段、测试、审计与修改纪律。 |
| [待办与遗留.md](待办与遗留.md) | 与箭头/输出相关的未解问题，不能由候选池覆盖替代。 |

“给定 Δ 能正确执行成下一状态”不等于“模型能自己提出并正确选择机理”。

## 二、数据治理、条件与动作支持

| 文件 | 重点 |
|---|---|
| [P2完成报告.md](P2完成报告.md) | FlowER 状态链、约 2.55M 步的数据管线、源断裂/bridge 区分、切分与未决限制。 |
| [P2阶段6_独立benchmark协议.md](P2阶段6_独立benchmark协议.md) | oMe-Gold 196 反应 / 858 步的独立 benchmark 设计与覆盖限制。 |
| [P3用户决策记录.md](P3用户决策记录.md) | bridge 不进入首版默认训练、动作支持、最小化及化学复核的真实决策。 |
| [P3字段覆盖与动作支持决策.md](P3字段覆盖与动作支持决策.md) | 训练覆盖与动作字段支持：键级/电荷/自由基为主；原子增删、立体等字段保留但首版不声称支持。 |
| [外部反应数据集调研.md](外部反应数据集调研.md) | 数据集来源、可及性、条件和适用范围的调研背景。 |
| [多步数据盘点.md](多步数据盘点.md) | 多步链结构、状态连续性与 data-scoping 的历史分析。 |
| [映射盲区调查结论.md](映射盲区调查结论.md) | 原子映射不足不是所有“未变”的保证，避免把 map_missing 当作真正的惰性状态。 |

P2 总链/步数、P3 的 train-cache、val/test cache 与各类评测抽样是不同口径。不要把数据管线总步数当作实际当前模型训练样本数。

## 三、固定缓存基线与候选拓广问题

| 文件 | 重点 |
|---|---|
| [P3_full128最终报告.md](P3_full128最终报告.md) | epoch 选择、固定缓存 clean-val/test proposal 与排名、首步/新键/多键分层。 |
| [P3覆盖率诊断.md](P3覆盖率诊断.md) | 源池/再生池差距、去重 bug、prefix/top-edit、扩 beam 与多样化 A/B，包含负结果。 |
| [P3输入特征与数据可用性规范.md](P3输入特征与数据可用性规范.md) | 输入、条件、availability/mask 和防泄漏要求。 |
| [P3模型与张量设计规范.md](P3模型与张量设计规范.md) | 三视图编码、Delta/候选的 tensor 接口与训练约定。 |
| [DeltaComposer设计.md](DeltaComposer设计.md) | 增量组建 full-Δ 组合的增量设计，不将其自动当为已证明的通用生成器。 |

固定缓存 test proposal 约 44.92%，条件 hit@5 约 99.82%。**条件命中高不能代替 proposal coverage 低的事实**。固定缓存、后续 online-prefix/completed 搜索源与之后 signature 去重不能混合成提高多少点的“版本进步”。

## 四、同源 completed-Δ 选择与成本

| 文件 | 重点 |
|---|---|
| [Lite0_score_first验证报告.md](Lite0_score_first验证报告.md) | score-before-apply 较完整 apply-first 路径的早期规范与对照。 |
| [Lite0全量val分片验证报告.md](Lite0全量val分片验证报告.md) | **41,745 步全量配对验证**：mean 62.08% → Ranker 67.26%，同时三键群 −3.7618pp；有真实新增/丢失和成本。 |
| [Lite0全量val执行与内存规范.md](Lite0全量val执行与内存规范.md) | 惰性选择、并行复原、内存校验、全局 cache-index 与 resume 规则。 |
| [CoverageRanker进展报告.md](CoverageRanker进展报告.md) | Prefix/full-Δ 头的工程状态、训练和遗留限制。小训练通过不等于完成覆盖训练。 |

不要把合法性候选数、最终占用的固定 pool、真实打分数量和实际 `apply_checked` 数混成一个成本指标。

## 五、三键退化、118 例根因与尾池保护

| 文件 | 重点 |
|---|---|
| [P3三键退化诊断与尾池保护方案.md](P3三键退化诊断与尾池保护方案.md) | 118/118 gold Δ 已在其中、合法可达；mean 排名 27–127、Ranker 131–764 的退化机制与尾池组合。 |
| [118例与同对照证据包](../data/p3_bond3_tail_evidence.zip) | 逐例诊断、tail96/tail101、其余 7 例复测、254 个同 index 对照、源码、审计和签名/成本测试。 |
| [配对摘要 JSON](../data/p3_bond3_tail_audit.json) | 目标位次、tail96 剩余样本、离散边界与对照 gain/loss。 |
| [CB集成验证 JSON](../data/p3_tail_pool_integration_test.json) | `cache_index=784` 的实际 CB 接口验证与成本记录（单例，不能扩展为全量成本承诺）。 |

`tail_quota=101` 在这组追踪中保持目标入池，但**尚未完成全量 val 验收**，同时只对一种特定选择失败做保护层修复；它不是普遍化学方案，也不应被解释成“所有三键问题已解决”。

## 六、下一方向：联合表示与困难训练（仍是计划）

| 文件 | 当前状态 |
|---|---|
| **[P3 FullDelta联合表示与困难候选训练设计.md](<P3 FullDelta联合表示与困难候选训练设计.md>)** | **仅设计，未实现新联合 head、未训练。** 包括原子/键 token、端点及键阶，困难候选和 A0/A1/A2 对比。 |
| [CoverageRanker实施方案.md](CoverageRanker实施方案.md) | 已有、可复用的初始化与训练框架/审计，不是当前完整联合打分器的验证结果。 |
| [GPU训练路线.md](GPU训练路线.md) | 历史路线/估算记录；当前文档整理不构成新增 GPU 费用或全量训练授权。 |

先验证新表示是否真的包含端点、键阶、原子补偿；再比较普通候选训练与同源困难候选训练。不要把仅仅在已知失败组“追回状态”当作完成通用覆盖和化学理解。

## 七、复现、旧设计和背景资料

- 探针和审计入口：[probes/README.md](../probes/README.md)
- 数据与证据入口：[data/README.md](../data/README.md)
- 环境、证据解压和不可复现边界：[REPRODUCIBILITY.md](REPRODUCIBILITY.md)
- 外部参考实现说明：[ArrowFinder README](ArrowFinder_README.md)
- 旧阶段/旧入口：[archive/README_P1阶段旧入口.md](archive/README_P1阶段旧入口.md)
- 旧设计与分析：`docs/archive/` 中的历史文件（用于理解演进，不要把其“当前计划”误作今天的现状）

## 八、如何参与

使用 Issue 模板：[研究建议入口](https://github.com/ningxling/mechgen/issues/new/choose)。

如果你愿意针对某一类失败给建议，请说明：

1. 是源生成、prefix、联合选择、监督标签、池多样性还是路径搜索的问题；
2. 你的假设、化学依据和对照；
3. 最小可证伪验证；
4. 可能造成的新问题与停止条件。

目录与具体问题见 **[REQUEST_FOR_COMMENTS.md](REQUEST_FOR_COMMENTS.md)**。
