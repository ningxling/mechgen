# Lite-0 score-before-apply 配对验证报告

## 结论

在 **epoch 2 best checkpoint、819 个固定 val 网格样本**上，复用原始 Ranker 选择完整 Δ，并采用 **score-before-apply**，将候选池覆盖从 **65.32% 提高到 69.84%（+4.52pp）**。仅约增加 **1.2 次 apply_checked/步**，没有执行上千次完整合法化。

这是一条有统计与成本证据支持的增量路线；本轮没有训练 CoverageRanker，没有引导 prefix，也没有新增 GPU 租约。

## 1. 实验契约

### 数据与模型
- checkpoint：`data/p3_full128_results/best_checkpoint.pt`
- 选中的 epoch：2
- checkpoint SHA-256：`9cfac4d8ca9f91b48ce91d6956234d51b9b36a96611e58fc60a93bf76effb354`
- vocab hash：`3c24f31d08f31a7f`
- 数据：完整 `p3_cache_val_ep28_b128p128`（41,745 步）上的固定 stride=51 网格，n=819
- CPU、单线程；没有新训练、GPU 新租约或全量缓存改写

### 唯一主要差异

对每个样本，只产生一次 raw-mean prefix 与电荷补全后的 completed Δ：

- **baseline**：按逐编辑平均分选择完整 Δ；
- **Lite-0**：对**同一 completed Δ 集合**使用原始 `Ranker.forward` 选择，然后只对入选/补足最终池的候选逐一执行 `apply_checked`。

两者均保持：beam=128、top_edits=96、max_actions=8、最终 pool≤128，`next_state.signature()` 去重，所有最终候选必须真实合法。

这里的指标是 **gold next-state signature 是否进入最终候选池**，不是完整机理路径正确率，也不是任意 ranker top-k 数值。

### 为什么直接使用原 Ranker.forward

最初通过 CoverageRanker 包装复用旧 Ranker 时，虽然新增列为零，矩阵形状/计算路径差异产生了约 1.14e-05 的分数误差。没有放宽阈值来“通过”，而是令本 Lite-0 的打分适配器**直接调用原始 `Ranker.forward`**。前 16 步中，原 Ranker 与适配器对候选的分数差为 **0**。

适配器在 score-before-apply 时的 `valid=True` 只是原模型的计算 mask，不是化学合法性声明；最终所有候选仍经 `apply_checked`。

## 2. 总体覆盖与配对显著性

| 方法 | 命中/总数 | 覆盖 |
|---|---:|---:|
| mean-complete | 535/819 | 65.32% |
| 原始 Ranker + score-first | **572/819** | **69.84%** |

- 净命中变化：**+37**
- Ranker 新增命中：**39**
- Ranker 丢失命中：**2**
- 配对 bootstrap 95% CI：**[+3.0525, +6.1050]pp**
- McNemar 精确双侧检验：**p = 7.8398443e-10**
- Bootstrap：5000 次，seed=20261204

这里的配对显著性按固定 819 步计算，不能代替全量 val/test，也不表示完整机理路径可靠性。两处新增丢失均保留，没有从结果中剔除。

## 3. 关键分层结果

| 分层 | n | mean命中 | Ranker命中 | 新增/丢失 | Δ覆盖 |
|---|---:|---:|---:|---:|---:|
| 首步 step=0 | 265 | 137 | 156 | **+19 / -0** | **+7.17pp** |
| step>0 | 554 | 398 | 416 | +20 / -2 | +3.25pp |
| 新增键 | 595 | 331 | 363 | **+32 / -0** | **+5.38pp** |
| 无新增键 | 224 | 204 | 209 | +7 / -2 | +2.23pp |
| Δ size=4 | 723 | 519 | 549 | +31 / -1 | +4.15pp |
| Δ size=6 | 8 | 4 | 4 | 0 / 0 | 0pp |

解释：增值主要集中在当前最困难的**首步和新增键组合**，且这两个子组在 819 网格中没有新增丢失。无新增键的 7 个新增命中伴随 2 个丢失，尚不能把 Ranker 当成任何情况下都更优的单调重排器。

Δ size=6 只有 8 个样本，不能从本小组的零差异推断大 Δ 已被解决。早期 prefix 剪枝造成的 completed 源缺失，也不能靠完整 Δ 重排挽救。

## 4. 成本：没有隐藏全量合法化

819 步实际平均：

| 成本项 | 数值 |
|---|---:|
| raw_completed / 步 | 1547.05 |
| completed_unique / 步 | 1253.72 |
| Ranker实际 scored_completed / 步 | 1253.72 |
| baseline apply_checked / 步 | 128.05 |
| **score-first apply_checked / 步** | **129.25** |

**score-first / baseline 的 apply_checked 比为 1.0094，约 +0.94%。**

完整 Δ 重排需要给大量 completed Δ 打分，成本没有被隐藏；只是模型批量打分与实际化学合法化被明确区分，没有给上千组合逐个执行 `apply_checked`。

### 与 apply-first 的精确对照

对 819 网格的前 16 步额外执行全部合法化的对照路径：

- `apply-first` 平均：**1237.625 次/步**
- `score-first` 平均：**130.25 次/步**
- 比值约：**9.50×** 减少执行次数
- 两种路径最终 signature 和数量：**16/16 完全一致**

这个 9.50× 是**前 16 步实际对照**，不是把全量 819 步 apply-first 的执行时间或执行次数假装测过。819 主实验中则始终是同一 completed 源下 mean vs score-first 的比较。

### 时间（CPU单线程）

- 共享 prefix/电荷补全：平均 **37.51ms/步**
- 原生 mean 候选收尾：平均 **28.85ms/步**
- Ranker score-first 收尾：平均 **63.57ms/步**

因此完成选择的收尾耗时约 **2.20×**，绝对额外开销约 **34.73ms/步**，而不是“免费提升”。总实验约 206.7 秒，包含 native 对照、前 16 步全部合法化及每步 replay 审计；不能拿总秒数直接推断生产路径的纯模型耗时。

## 5. 审计与产物完整性

已运行 `probes/audit_p3_lite0_score_first.py`：**PASSED**。

- 819 条原始记录无重复，网格位置、split、样本计数一致；
- 原始 probe 代码 SHA 与 checkpoint SHA 一致，实验开始后未热替换脚本或模型；
- `scored_completed == completed_unique`，没有把最终 pool=128 当成前置打分数量；
- native 对照 8/8：Δ、signature、候选数一致；
- apply-first 对照 16/16：signature、数量一致，score-first 执行次数不超过 apply-first；
- 原 Ranker.forward 与打分适配器差值：0；
- 每步完整重放：819/819 一致；
- 每步 pool≤128、`apply_checked≤completed_unique`；gold 注入调用为 0；
- 精确 McNemar 未四舍五入为“0”，保留约 7.84e-10 的实际 p 值。

文件：
- `probes/probe_p3_lite0_score_first.py`：配对实验入口；
- `probes/audit_p3_lite0_score_first.py`：逐条记录、契约、哈希与显著性复核；
- `data/p3_lite0_score_first_ep2_val819.json`：主结果与聚合指标；
- `data/p3_lite0_score_first_ep2_val819.jsonl`：每一个样本的真实记录，可用于 resume 与错误分析；
- `data/p3_lite0_score_first_ep2_val819_audit.json`：逐项审计与精确统计结果。

## 6. 结论的边界与下一步

**支持**：完整 Δ 的联合选择是必要且有效的；score-before-apply 使其不会退化成上千次合法化的昂贵方案。对困难的首步/新增键组合确有正向信号。

**不支持**：
- 把本 819 步、在线生成的覆盖改善回填成固定缓存全量 val/test 或历史 45.29%/44.92%；
- 声称 CoverageRanker 新 prefix 头已训练成功，或 prefix 难题已被挽救；
- 声称完整机理、所有键编辑规模或未来 test 均会提升；
- 为追求更多候选而扩大 gold 注入、隐藏扩枚举或提前丢弃两处新增丢失。

### 建议的后续顺序

1. **优先将 Lite-0 扩展到全量 val 的同源配对验证**，评估其真实总体覆盖率与成本分布，再讨论是否成为后续候选生成的主路径。
2. 保留全部 39 个新增、2 个丢失的具体样本，检查 Ranker 在哪类 Δ 上会错排，避免只优化平均指标。
3. prefix 尚未被本实验改变。若 remaining failure 仍集中在早剪枝，再优化 CoverageRanker 的**批量 prefix 打分**，而不是立刻进行全量新模型训练。
4. 模型/池级的 paired coverage 与成本都稳定后，才讨论 P4 的路径搜索与终止；不把这次单步候选覆盖提升称作完整机理生成成功。
