# DeltaComposer-Lite：尽量复用现有 P3 的联合 Δ 生成方案

## 默认原则：不为“新架构”换掉已经有效的部分

用户已明确“尽量在原有基础上，如确有必要再加新结构”。因此默认不是另造一个完整自回归生成模型，而是按证据做最小增量：

- 复用现有 `Encoder`、三视图/条件输入、原子规范顺序、显式 H/map 规则与 vocab；
- 复用 `Proposer` 的原子/键动作候选与电荷补全；
- 复用 `apply_checked` 合法性检查与修复后的 `Graph.signature()` 去重；
- 复用当前已经较强的 `Ranker`，先不假设必须新训一个大模型；
- 只有**全组合/前缀组合选择**仍明显不足时，才增加一个小的 Δ-set 头；完整自回归解码器只作后备。

目标仍限定于 P3 的下一中间态候选覆盖，不把单步 coverage 当成完整机理成功率。gold 仅作训练标签，不进入图输入或 clean 评测候选池。

## 第 0 步：先用现有 Ranker 做全组合评分（无需新模型）

目前组合选择主要用 Proposer 的逐编辑 logit 平均值，而 Ranker 已经会利用 `pool(G_t),pool(G_0),pool(G_target)+candidate_embedding` 给完整候选打分，且 `hit@1/proposal recall` 接近 93%。这本身就是现成的**整组编辑兼容性打分器**，不应闲置。

优先做一个最小 A/B：

### 原流程
`Proposer edit logits → beam/电荷补全 → 按平均编辑分取前128 → apply_checked → signature去重`

### Lite-0 流程
`Proposer edit logits → 产生组合前缀/电荷补全 → 用现有 Ranker 对完整Δ联合排序 → 固定pool内选128 → apply_checked → signature去重`

目的：判断“已经完成但旧平均分排名靠后的 gold”能否被现有 Ranker 救回。主要针对此前 final-pool cut，不提前承诺解决早期 beam prune。

实现时应显式记录：
- `scored_completed_count` 与 `apply_checked_count`，不能只说最终 pool=128 就隐藏额外全组合打分成本；
- 原 raw score 与 Ranker 分数分开保存，不能用 gold 来选择是否走该流程；
- 候选 generation 版本与缓存版本分开，不重写固定缓存基线的历史数字。

若这一步已有稳定收益，就没有必要先训练新的生成模型。

## 第 1 步：仅必要时增加 Δ-set Compatibility Head

如果早期 beam prune 仍显著，增加一个**小的集合打分头**，而不是重写整套生成器。

### 输入与表示

沿用当前图节点编码和动作枚举，把每个候选编辑子集表示为：

\[
E_S = \operatorname{AttnPool}\left(
  \{\operatorname{EmbedEdit}(a)\mid a\in S\};
  \operatorname{pool}(G_t),\operatorname{pool}(G_0),\operatorname{pool}(G_\text{target})
\right)
\]

`EmbedEdit(a)` 复用现有的 atom/bond/pair 编码方式，额外带上：
- atom 或 bond 的局部索引；
- 动作类型、charge/radical/order 值；
- 当前 old order / new order；
- 当前累计电荷、编辑数量与 prefix 标记。

建议先尝试 **1 层 set-attention + 1 个轻量 MLP**，而不是完整因果生成器。集合头天然不依赖动作排列，也不要求中间部分 Δ 在化学上独立合法。

### 输出

`S(S,G_t,G_0,G_target)` 是一个**组合兼容性分数**，用于 beam 中挑选更有希望完成的一组编辑。它不是直接的化学能量，也不能把合法负例都解释成不合理机理。

### 训练标签

- **正例**：gold Δ，以及 gold Δ 的合法子集（表示“可以完成的一组编辑”，而不是宣称子集本身是完整反应）。
- **负例/困难对照**：当前生成流程中的其它合法组合/前缀。它们只能被当成覆盖率学习对照，不能解释为化学上不合理。

gold Δ 及子集仅用于训练标签，不作为当前/初始/目标图特征或正式评测候选注入。

### 损失

首选 contrastive/listwise 目标：
`Score(gold 或其子集) > Score(beam 中的困难对照组合`，按序列组归一化。可以在主损失之后保留独立 Ranker loss，但 coverage head 与 scorer 的角色和评估必须分别报告。

### 推理

在**相同 beam 宽度和深度上限**下，把逐编辑平均分替换为 Δ-set compatibility score：
- prefix 仍由现有动作枚举和电荷可行性约束产生；
- 子集之间只做冲突/守恒可行性剪枝，不要求每个 prefix 都能通过最终合法性检查；
- 完整 Δ 再统一 `apply_checked`，再按 `Graph.signature()` 去重；
- `max_actions=8`、pool cap、gold 隔离保持不变。

这一步主要针对 **beam prune=17%** 的组合问题，比单纯调大 top-edits 或随机 Gumbel 更有针对性。

## 第 2 步（后备）：小规模条件前缀解码器

只有 Δ-set 头仍不能稳定超过原 baseline 时，才考虑联合 AR：
\[
p(\Delta\mid G_t,G_0,G_\text{target})
=\prod_i p(a_i\mid a_{<i},G_t,G_0,G_\text{target}).
\]

即使启用，也必须复用现有 Encoder、动作空间、标签隔离和合法化；只把 beam 的联合打分部分换成约 2 层的小 prefix decoder，而不是另起全新大模型或换掉 ranker。

序列规范只用于模型计算，不代表电子/化学时间顺序。Δ 仍按集合处理。第 1 步未证伪前，不把这项复杂结构当默认选择。

## 训练与缓存复用

- `inputs` 与 vocab 不变；gold Δ 仍是独立标签。
- 可由现有缓存的 `g_t`、`gold_delta`、`cur_keys` 派生**独立**动作集合/前缀标签，不能把该标签混入图特征。
- 初始化已有 Encoder/Ranker 时用 `init_weights` 语义：全新 optimizer、scheduler、epoch；不与 `resume` 混淆。
- 全量再生之前先做小规模 train-only 实验，独立 val 评估；test 不参与调参。
- 先前固定的三 epoch 基线保持原版本原口径，不热替换代码或回填指标。

## 验收门槛与成本控制

### 对照
A. 当前 Proposer + 原 beam/平均分 + 修复后 signature 去重；
B. Lite-0：同组合来源，但由现有 Ranker 选完整 Δ；
C. Lite-1：Δ-set head 驱动 prefix 选择，其余不变。

### 必须同时报告
- 完整下一中间态 coverage、首步 coverage；
- raw-edit 覆盖、completed 覆盖、最终合法覆盖；
- scored completed / apply_checked 调用数、生成 ms/步；
- 最终 pool 数、next-state 多样性；
- paired gains/losses 和 bootstrap CI / McNemar，而不是只看 1 个净新增。

固定候选 pool cap、max_actions、合法化、signature、输入张量和抽样集合。**scored_completed 数量和 prefix 预算也必须对齐或明确列成本**，不能以“最后池相同”掩盖前置十倍枚举。

只有稳定超过原 baseline、尤其首步 coverage 改善且成本可接受时，才值得扩为完整训练与再生缓存；否则保留现有模型，不为架构新颖性继续扩大实验。

## 风险与边界

- Lite-0 主要帮助终池排序，不保证救回早已在 prefix 阶段丢失的组合。
- 前缀集合头的正负例是覆盖监督标签，不等于每个部分 Δ 都有独立化学意义；不能用这些标签证伪所有合法候选。
- `apply_checked` 只在完整 Δ 执行；若要求每个 prefix 电荷/价态都合法，会误删本来需要配对编辑的真实路径。
- 任何新结构都不能修复不在动作空间、数据分布或标签覆盖中的反应类型。
- 单步覆盖改善不是完整机理路径成功率；P4 仍须独立做串链与终态验收。
