# 探针脚本索引

一次性测量脚本。**每个脚本对应 docs 里的一个结论**，留着是为了「数字可复现」。

运行前设：`PY=D:\dsh vm工作区\.venv-ocr\Scripts\python.exe`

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
