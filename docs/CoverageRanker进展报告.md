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

## 6. Root 复核：架构、真实小训练与 beam 已跑通（2026-12-04）

### 实际交付与通过项

- `mechgen/p3/coverage.py`：CoverageRanker 完整模型、14 维 prefix 特征、子集与同 k 配对、full/prefix loss、显式 skipped；
- `mechgen/p3/train_coverage.py`：真实 train-cache 训练、梯度白名单、历史与 opt/sched/rng、resume/init_weights；
- `mechgen/p3/coverage_beam.py`：raw_mean/model prefix、完整 Δ 两种 apply_first 路径、成本计数；
- `probes/audit_p3_coverage.py`、`probes/smoke_p3_coverage_train.py`、`probes/audit_p3_coverage_beam.py`。

Root 独立实跑结果：

| 项目 | 结果 |
|---|---|
| CoverageRanker 模型审计 | **10/10 通过** |
| 真实 train 小训练 | **3/3 通过** |
| coverage beam 审计 | **301/301 通过** |
| 原 strict 回归 | **10/10 通过** |

### 两项 root 审查修正，均已重新验收

1. **完整 Δ 不能绕过新 prefix_score。**
   已统一 full/prefix 都调用 prefix_score。`feature_scale` 与新列零初始化保留加载等价，但新头会随训练改变；独立 full InfoNCE 的首末层均有非零梯度。

2. **双零鞍点已解除。**
   发现 `feature_scale=0` 与新列权重=0 会使二者梯度相互乘零，prefix 特征永远无法学习。改为 **feature_scale=1、新列权重=0**：加载时仍与旧 Ranker 最大差 `7.63e-06`（阈值 1e-5），但新列能收到梯度。实测 full/prefix loss 下新列非零，真实 Adam step 后离开零；checkpoint 按保存值恢复，不覆盖历史 scale。

### 真实小训练（只证明可训练闭环，不是覆盖提升）

- train manifest split=train，vocab hash=3c24f31d08f31a7f；
- 16 个 train step 样本，batch=4，CPU 单线程；
- 初始 8 个 optimizer step + resume 4 个，均 finite loss、非零梯度且参数实际更新；
- `resume==continuous` 的模型/opt/sched/RNG/history 完全一致；init_weights 从 epoch 0 与全新 optimizer 起步；
- 小训练末段 scale 与新增列均离开初值，新增列数/最大绝对值已在 `.tmp/coverage_smoke_train/smoke_results.json` 记录。

### beam/成本

- 前 8 步 native 与 raw-mean 的 edit-id states、payload、Delta/signature/count 全部一致；
- 所有真实模型候选均重新 execute_candidate，pool≤128，next_state 无重复；
- gold 注入和 SMILES 身份旁路调用均为 0；全局 RNG 未被改变；
- complete 的 apply_first=False 显著减少 apply_checked 次数；prefix 逐集合打分仍有显著成本，当前实现可运行但**不能宣称已具备全量生成效率**。

### 尚未完成

- 尚未做训练后 checkpoint 的 val/test paired coverage 证明；
- 尚未做全量或 CUDA coverage 训练，不能从小训练 loss 推断化学覆盖提升；
- prefix 的计算成本仍需后续优化或明确报告为限制；
- 固定缓存基线的最终 best/test 继续独立验收，不能与此处架构/smoke 混为一谈。

## 7. 训练后 checkpoint 的真实推理闭环

新增 `probes/probe_p3_coverage_checkpoint.py` 与 `probes/p3_coverage_checkpoint_smoke.json`，使用真实训练后 `ckpt_ep2.pt` 在 val 上做 native、初始化 Ranker 完整 Δ、训练后完整 Δ、训练后 prefix 四条路径对比。

4 个预定义等间隔样例上：
- 全部候选重新 execute_candidate 合法、next_state 无重复、pool≤128；gold 注入为 0；
- `apply_first=False` 与 `apply_first=True` 的首例最终 signatures 一致，apply_checked 由 643 降为 128；
- 完整 Δ 路径实测约 **0.24–0.45s/步**；prefix 路径约 **19.0–22.2s/步**，prefix score 是主要成本；
- prefix 每步约 6.8–7.0 万个 prefix score items，必须明确成本，不能只报最终 pool cap=128；
- prefix 与 native 的候选 Jaccard 为 **0–0.1278**，说明 prefix 确实在改变探索的组合，而不是只改显示排序；
- 四个样例各方法的金标命中均为 3/4，与 native 一致。**不能拿这一小组命中率推断总体 coverage，也不能据此声称 prefix 有提升或下降。**

已保存后续训练资产：`data/p3_coverage_smoke/`，包含 `ckpt_ep2.pt`、完整 history、manifest、真实 smoke 结果、SHA-256 和使用说明。下一次应使用 `init_weights` 进行新的 optimizer/lr/epoch 训练；原小实验的真实 resume 已单独通过等价性审计。

### 下一次训练前的明确约束

1. 先做 paired coverage（同 val、同预算/合法化/抽样）再扩大训练；不以 smoke loss 或小规模命中变化代替 coverage 证据。
2. 当前 prefix 打分实现可运行但昂贵，必须先做批量评分或明确把 prefix 限制为小实验，不能直接承诺全量数据生成。
3. CUDA 路径和长时间收敛尚未验证；今天完成的是**可训练架构 + 真实小训练 + 推理闭环**，不是已证明高覆盖的生产模型。
