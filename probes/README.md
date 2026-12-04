# 探针脚本索引

一次性测量脚本。**每个脚本对应 docs 里的一个结论**，留着是为了「数字可复现」。

运行前设：按 [复现说明](../docs/REPRODUCIBILITY.md) 获得所需环境，并从仓库根目录执行。以下历史上的 `PY=D:\dsh vm工作区\.venv-ocr\Scripts\python.exe` 仅为本项目原研发环境示例，并非第三方环境要求。

## 近期 P3 候选、配对验证与尾池诊断

这些入口与最近 stage 的实证绑定。**它们不是对所有化学类型的成功证明**，读取结果时请带上数据口径、候选源、预算和模型/代码 hash。

| 脚本 | 用途 | 主要文档/证据 |
|---|---|---|
| `probe_p3_lite0_score_first.py` | 原 Ranker.forward 的 score-first 对照与候选方法 | [Lite-0全量 val 报告](../docs/Lite0全量val分片验证报告.md) |
| `run_p3_lite0_full_val.py` | 同源 completed-Δ，mean 与原 Ranker 配对执行 | 同上 |
| `lite0_stream_select.py`、`lite0_parallel_worker.py` | 惰性索引选择、worker 内存保护与分片续跑 | [内存与执行规范](../docs/Lite0全量val执行与内存规范.md) |
| `merge_lite0_val_workers.py`、`audit_p3_lite0_full_val.py` | 按全局 cache-index 拼接、精确配对/显著性与 replay 审计 | [全量 val 报告](../docs/Lite0全量val分片验证报告.md) |
| `bond3_selector_analysis.py` | 复原 118 个三键退化目标及 mean-tail / mean-head 候选轨迹 | [三键退化方案](../docs/P3三键退化诊断与尾池保护方案.md) |
| `audit_bond3_tail.py` | 根因、rank 位置、对照 gain/loss 及固定 K 的离散保护审计 | [配对审计 JSON](../data/p3_bond3_tail_audit.json) |
| `test_tail_pool.py` | 新尾池选择器的端点、源一致性、真实 P3、CB、成本/内存验证 | [集成测试 JSON](../data/p3_tail_pool_integration_test.json) |
| `audit_p3_target_correspondence.py` | 零学习 diff(G_t,G_target) 基线；打乱 current↔target 对应检验 Encoder 是否读取 corr（只需 FlowER 官方 val.txt） | [外部评审](../docs/外部评审_目标对应未接入与止损建议.md) · [结果 JSON](../data/p3_target_correspondence_audit.json) |

### 一个只用于核对接口的真实案例

```bash
python -X utf8 probes/test_tail_pool.py
```

这会实际生成真实样本 `cache_index=784` 的候选并核对尾池、原 mean 与 Ranker 端点。需要既定模型/cache/相关本地资产，**模型/cache/原始资料是否具备请参阅 [数据导航](../data/README.md) 和 [复现说明](../docs/REPRODUCIBILITY.md)**；不是一个纯离线下载即可运行的演示。

### 全量或较长用途

不要把小型 stride 探针、小型 smoke 或 directory 中的旧指标直接等同于全量 val。新版完整步骤结果应依据完整 manifest、原始 hash 记录与同一 cache-index 的 paired replay 判断。

下面是原有的历史探针索引。

## 数据质量

| 脚本 | 回答什么 | 结论落到 |
|---|---|---|
| `probe_quality2.py` | PMechDB 解析率、Δ 重建率、脏数据类型 | P0 报告 |
| `probe_stats.py` | 反应中心规模、箭头数分布、条件覆盖 | 设计文档 V2 |
| `probe_repr_gaps.py` | 自由基/立体化学/多组分的占比 | 设计文档 V2 |

## 反应中心与差分

| 脚本 | 回答什么 | 结论 |
|---|---|---|
| `probe_diff3.py` | 图差分能否覆盖箭头端点（+1shell/+ring） | 端点覆盖 98.17% |
| `probe_diff_guidance.py` | 用「当前 vs 终产物」差分指引导候选生成 | recall 0.797，分支因子降两数量级 |

## Δ 表示

| 脚本 | 回答什么 | 结论 |
|---|---|---|
| `probe_delta_v5.py` | 完整 Δ vs 剔除芳香键的 Δ（对比） | 芳香化已在表示层消化，无额外收益 |
| `probe_gen_feasibility.py` | 单步改动规模、产物大小 | 中位 2.5 原子，故用 Δ 不用整分子 |
| `probe_reaction_center_delta.py` | 只算「有 map 的原子」是否可行 | **12.78%，错误方向**（无 map ≠ 不变） |
| `probe_mcs_align.py` | MCS 对齐能否修复未映射原子 | **7.73%，不可用** |

## 芳香处理

| 脚本 | 回答什么 | 结论 |
|---|---|---|
| `probe_ring_types.py` | 各类芳环的出现/扰动频率 | 苯 1.9% / 六元杂 14.0% / 五元杂 6.1% |
| `probe_arom_loss.py` | 各类环的芳香性丧失率 | 五元杂 0.79%，故不当作芳香 |
| `probe_dual_arom.py` | 芳香式 vs Kekulé 式的差分差异 | 6.1% 的步不一致 → 需双视图 |

## 氢与组分

| 脚本 | 回答什么 | 结论 |
|---|---|---|
| `probe_h_transfer.py` | 质子转移 / 氢负转移各占多少 | PMechDB 41.1% / 39.5% |
| `debug_h_encoding.py` | FlowER 里质子转移怎么编码 | 靠电荷变化，只有 1.2% 真移动 H |
| `probe_balance_inert.py` | 配平法判定惰性组分的可靠性 | 94% 每步都在（真惰性） |
| `probe_spectator_risk.py` | 按含金属判催化剂的风险 | 预警：不能按金属判 |

## 成本与可行性

| 脚本 | 回答什么 | 结论 |
|---|---|---|
| `probe_cost.py` | 单个状态枚举+执行的成本 | 执行 0.4ms/个，全跑 1.3–4.1s |
| `probe_p1_risks.py` | P1 执行器的隐藏隐患 | 发现 H 隐式/1.5键级两个问题 |

## 数据审阅

| 脚本 | 用途 |
|---|---|
| `sample10.py` | 旧的抽样输出（被 make_review 取代） |
| `make_review.py` | 生成 `docs/抽检10条.txt`（给化学家判断基元步质量） |
| `verify_steps.py` | 用旧 orgop 执行 10 条链 → **0% 通过**（暴露缺显式 H） |

## archive/

被后续版本取代、或本身有 bug 的早期脚本。**不要用**，只留作演进记录：

- `probe_diff.py` / `probe_diff2.py` → 被 `probe_diff3.py` 取代
- `probe_quality.py` → 有 `removeHs` bug，被 `probe_quality2.py` 取代
- `probe_kekule_count{1..4}.py` → Kekulé 枚举有累积双键 bug，结论并入 `probe_ring_types.py`
- `probe_delta.py` / `probe_delta2.py` / `probe_delta_v4.py` → 被 `probe_delta_v5.py` 取代
- `debug_proton.py` / `debug_proton2.py` → 早期调试，结论已在 P1 报告
