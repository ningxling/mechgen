---
name: "研究建议 / Research advice"
about: "对候选生成、联合打分、困难样本、路径搜索、数据与支持域提出可检验建议"
title: "[研究建议] "
---

<!-- 欢迎只提一个有依据的观点，不必回答所有问题。
请先读：项目状态 docs/PROJECT_STATUS.md 和 docs/REQUEST_FOR_COMMENTS.md。 -->

## 这条建议涉及哪一层？

<!-- 可选多项，但请说明优先级。 -->

- [ ] raw edit / prefix / 候选可达性
- [ ] full-Δ 联合表示与完整候选排序
- [ ] 困难候选与监督标签/多路径
- [ ] 有限池的多样性/选择策略
- [ ] 多步目标可达性、搜索与回退
- [ ] 数据、条件、立体与支持域
- [ ] 复现、成本、内存与统计口径

## 建议

<!-- 您建议改什么？相比于继续调 tail 参数、增加 prefix head 或扩大训练，为什么它更应该优先？ -->

## 依据与假设

<!-- 可以来自代码、文献、化学理由、项目数据或一个小反例。
区分：已证实事实、您的推测、需要化学家判断的部分。 -->

## 最小可证伪实验

<!-- 请说明一个比较精益的对照：
- 冻结什么（模型、源、prefix、动作、合法化、signature、cap 等）
- 只改变什么主要因子
- 用什么 train/dev/holdout（不要通过 val/test 调拟合）
- 应测 overall / first-step / new-bond / 不同 bond_changes / presence@128 / hit@k / 成本中的哪些指标
-->

## 失败时的边界与停止条件

<!-- 您最担心这类建议引起哪类新问题？什么结果说明应该停止，而不是继续加补丁？ -->

## 相关信息（可选）

<!-- 可附链到具体文档、模型/权重、文献、配置或一个小样例。 -->

---

### 如果是具体化学案例，请尽量补充

没有这些信息也欢迎讨论；有这些数据会更容易定位问题。

| 项目 | 信息 |
|---|---|
| split、全局 `cache_index` |  |
| `chain_id + step` |  |
| 模型 checkpoint / vocab hash |  |
| 代码 commit / 生成配置 |  |
| 候选源与 `prefix_mode / complete_mode` |  |
| beam / top-edits / max_actions / pool cap |  |
| 当前 Δ 和正确目标 signature（如可公开） |  |
| mean 与 Ranker 分数/名次 |  |
| 失败类别 | raw-edit / prefix / completed / 执行 / 选择 / 去重（请圈定） |
| 是否可能存在合理替代机理，是否经过化学复核 |  |

**提示：**`sample_i` 不能跨 worker 充当全局身份，请优先提供全局 `cache_index`。是否提供结构图、标签及敏感资产，由您依据分享权限决定。

参考入口：

- [项目阶段与未决问题](https://github.com/ningxling/mechgen/blob/main/docs/PROJECT_STATUS.md)
- [建议征求与具体讨论问题](https://github.com/ningxling/mechgen/blob/main/docs/REQUEST_FOR_COMMENTS.md)
- [数据与证据说明](https://github.com/ningxling/mechgen/blob/main/data/README.md)
