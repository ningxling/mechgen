# P2 阶段 6：独立中间体路径 benchmark 协议

**版本**：`independent-state-v1`
**日期**：2026-12-02
**冻结评测集**：oMe-Gold（196 反应 / 858 步），`data/benchmark_independent_v1/`
**性质**：**只评测，绝不进入训练**。

## 1. 为什么是状态身份评测，不是 Δ 重建

oMe-Gold 的 858 个中间体步中**仅 4 步含原子映射**。无映射就无法可靠重建 Δ（与 350 benchmark 同理，MCS 对齐重建率仅 7.73%）。因此本基准评测**中间体状态序列的身份匹配**，而不是原子级箭头/Δ。

- 状态身份 = 芳香/Kekulé 归一、**保留立体与互变异构差异**的 canonical isomeric SMILES（`removeHs=False`，质子转移中间体的显式 H 必须保留）。
- 负对照已验证：互变异构（`C=CO` vs `CC=O`）、对映体（`F[C@H](Cl)Br` vs `F[C@@H](Cl)Br`）身份**不同**，不会被误判匹配。

## 2. 评测任务与指标

任务：给定反应物 + 条件 + 最终产物，预测中间体状态序列（与 P3 中间体预测阶段一致，**不取箭头**）。

| 指标 | 定义 | 说明 |
|---|---|---|
| **Intermediate Hit@k** | 某步金标中间体身份出现在预测 top-k 候选状态中的比例 | 主指标；k=1,5,10 |
| **Path Completion Rate** | 全部金标中间体按序被匹配的案例比例 | 整链成功率 |
| **Step-type Accuracy** | 预测步类型 vs 金标类型（oMe 11 类）| 辅助；proton_transfer/addition/elimination 等 |
| **Final Product Match** | 终点产物身份匹配 | 端点正确性 |

报告须按 **难度（easy 35 / medium 138 / hard 23）** 与 **步类型** 分层，不得只报总均值。

## 3. 基线与统计功效（必须承认）

- **基线**：先报平凡基线（如「直接输出最终产物」「反应物最近邻」）确立下限，再报 P3 模型；没有基线的准确率无意义。
- **统计功效**：196 例属**冒烟规模**。p≈0.5 时 95% 二项置信区间约 ±7%；两个模型差几个百分点可能不显著。
- **正式比较**需更大 held-out：从 FlowER test（29,076 链，防泄漏切分后）切独立子集做有功效的对比；oMe-Gold 作**外部独立**检验，二者互补，不可互相替代。

## 4. 去污染

- 用与 FlowER **相同的共振不变反应指纹**（首步反应物 + 末步产物）检查 oMe 反应是否落在 FlowER 训练集指纹集合（227,782 个唯一 train 指纹）。
- 结果：**精确指纹重叠 = 0**，196 例全干净，指纹计算 0 失败。
- **诚实边界**：oMe-Gold 与 FlowER 的 SMILES 写法不同，精确指纹重叠**可能低估模板级重叠**（同一反应类型不同底物）。oMe-Gold 是人工 curated 教材反应，与 USPTO 派生的 FlowER 来源不同，但「模板外独立性」不能仅凭 0 精确重叠断言。报告须保留此 caveat。

## 5. 与两阶段边界一致

- 中间体预测阶段：**不取箭头**（oMe 本无箭头标签）。
- 已知中间体补箭头是后续第二阶段；oMe-Gold 不提供箭头金标，不能用于箭头评测。
- 立体机理：oMe 含立体中间体，但 FlowER 训练立体覆盖为 0，**训练覆盖与评测覆盖不匹配**须单独报告，不得声称已解决立体机理。

## 6. 数据可用性与获取需求

| 基准 | 状态 | 用途 |
|---|---|---|
| **oMe-Gold** | ✅ 全量本地（196/858）| 已冻结独立评测 |
| **FukuyamaBench** | ⚠️ 仅 1 例样本本地，全量 319 案例未下载 |  richer：分步条件 + 角色标签（substrate/reagent/intermediate/leaving）；获取后作第二套独立评测 |
| **350 benchmark** | ❌ 源不在本地（PMechDB zip 是 12,799 条箭头码数据，非 350）| 教材级冒烟测试；需获取 Clayden 教材子集（Step 1–7 Target 列）|

**阶段 6 当前交付**：oMe-Gold 独立 benchmark + 本协议。350 与 Fukuyama 全量是**获取 follow-up**，用于扩大评测覆盖与功效，不阻塞当前独立评测成立。

## 7. 实现与测试

- 实现：`mechgen/p2/benchmark.py`（load_ome_gold / canonical_identity / decontaminate / build_benchmark）。
- 测试：`probes/audit_p2_benchmark.py` **9/9**（含防静默 None 守卫、芳香归一、互变异构/对映体负对照、多碎片合并、真实 196 例冻结、去污染、确定性）。
- 已知限制：`core.to_rdkit` 对个别含 E/Z 的 oMe 分子有立体键恢复 RuntimeWarning（非致命，指纹仍算出）；属 core 立体边缘问题，单独跟踪。
