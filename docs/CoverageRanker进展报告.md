# CoverageRanker 进展报告（实现中，不宣称已完成）

## 1. 当前阶段

**进行中**：按 `docs/CoverageRanker实施方案.md` 实现可训练的 CoverageRanker、prefix beam 与真实小训练闭环。当前报告只记录已完成的对照实验与待验收项；不能把本报告当作 coverage 模型已训练完成的证明。

正在收尾的另一条固定缓存基线保持独立：第二个 epoch 的 val（n=2000）为 proposal recall=45.65%、hit@1=42.75%、hit@5=45.45%、hit@10=45.60%；与第一个 epoch 基本持平。第三个 epoch 已开始，尚未到最终 best/test 验收。

## 2. 已完成的对照证据

### 2.1 候选治理 bug 已修复

末次去重已从 RDKit 规范 SMILES 改为 `next_state.signature()`，与 clean 评估完全一致，解决芳香 Kekulé 布局不同导致 gold 被错误合并的问题。相同全量 ep0、819 个代表性步、同配置下，真实候选命中 **52.01% → 57.26%**。严格回归已通过，不把旧固定缓存的历史结果回填放大。

### 2.2 多样化并非当前解药

同池 A/B 中，top-192 没有新增命中，Gumbel 多样化净损 2 个命中且更昂贵；hybrid 仅新增 1 个，不能当作可靠提升。见 `probes/probe_p3_diverse_ab.py`、`probes/p3_diverse_ab_results.json`。

### 2.3 Lite-0：复用现有 Ranker 给完整 Δ 重排

`probes/probe_p3_lite0.py` 在相同模型、同一批 completed Δ、相同 prefix beam 与电荷补全下，唯一改变是完整 Δ 的选择器：逐编辑平均分 vs 现有 Ranker。

128 个等间隔样本上：

| 方法 | 候选命中 | 首步命中 | 每步 apply_checked | 最终 pool |
|---|---:|---:|---:|---:|
| 平均分/native | 74/128 = 57.81% | 21/39 = 53.85% | 128 | 128 |
| 现有 Ranker 完整 Δ 重排 | **82/128 = 64.06%** | **23/39 = 58.97%** | **1286.4** | 128 |

- Ranker 新增 8、丢失 0；
- paired bootstrap Δ95% CI **[+2.34,+10.94]pp**；
- McNemar exact **p=0.0078125**；
- native 等价核对：前 8 个样本 signature/count 完全一致；
- 每步 scored_completed/apply_checked 平均 1286.4，而 baseline 为 128，约 10×。

限制 scored_completed=256 时，覆盖为 77/128=60.16%，仅比 baseline 新增 3 个；apply_checked=256/步，约 2×。**这表明收益与前置 completed 打分预算强相关，不能把全部收益算作模型架构收益。**

证据文件：`probes/p3_lite0_all_results.json`（含 paired stats）、`probes/p3_lite_bounded256_results.json`。

## 3. 已确定的增量架构，而不是另起大模型

`CoverageRanker` 按 `docs/CoverageRanker实施方案.md` 实现：

- 复用 Encoder 与 Ranker 的 candidate embedding/edit_proj；
- deepcopy 现有 Ranker.score，扩展 14 个 prefix 特征，`feature_scale=0` 初始化，使加载时完整 Δ 的输出与旧 Ranker 数值一致；
- 完整 Δ 对比学习 + 同 k 的合法前缀/子集对照；
- 不把 prefix 子集当成必须立即合法/守恒的完整中间态；完整 Δ 最终才 apply_checked；
- 真负例排除 gold，找不到同 k 负例显式 skip；
- 默认冻结 Encoder，只训练指定组合头/编辑投影/feature_scale；
- 新任务 init_weights 与真实 resume 严格区分；
- raw-mean beam 与 native 等价核对后，才允许把 prefix score 的差异归因于模型。

完整自回归 DeltaComposer 不再是默认起点，只有小增量路线失败后才考虑。

## 4. 必须完成的验收，尚未全部完成

1. 加载时 `score_many(eos=True)` 与旧 Ranker.forward 数值等价。
2. 多样本、排列、NaN、gold 隔离、子集/同 k/负例过滤。
3. prefix loss 可反传，冻结 Encoder 不更新，指定层确有非零更新。
4. 真实缓存小训练，finite loss、history、保存/加载/短 resume，且 `resume==continuous`。
5. raw-mean beam 与 native edit-id states/signature/count 匹配。
6. apply_first 两模式的成本与结果对照，尤其是“先打分、后执行”是否保留合法候选及 Lite-0 收益。
7. 同池、同 prefix 预算下的 paired coverage 评估；不能只报 loss 或更长列表。

## 5. 后续报告规则

每个阶段分别记录：模型/缓存版本、seed、输入样本、pool cap、max_actions、prefix 预算、scored_completed、apply_checked、wall time、skip/failure。只报告 paired gain/loss 与 CI，不凭 loss 下降或架构新颖性宣称覆盖模型成功。若小训练失败或 prefix 未达预期，也如实报告，不把“搭好架构”改写成“已解决覆盖”。
