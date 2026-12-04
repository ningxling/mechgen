# P3 full-Δ 联合表示与困难候选排序训练设计

> 状态：**计划/设计稿，尚未开始实现新联合头，也没有开始其训练**。
>
> 本文件不是新的实验结果，不授权默认切换当前生成策略，也不构成新增 GPU 租用或费用的授权。

## 0. 决策与目标

### 0.1 已确认的诊断起点

对全量 val 中原 mean 命中、原 Ranker 丢失且 `bond_changes=3` 的 118 个步骤，已经逐一恢复同一 raw-mean prefix、edit 枚举、completed-Δ 源和原 Ranker 排序。结果为：

- **118/118**：gold Δ 已在唯一 completed Δ 集合中；
- **118/118**：gold Δ 可实际合法执行，所得 `next_state.signature()` 等于缓存 gold 签名；
- **118/118**：匹配目标状态的 Δ 就是 gold Δ，且诊断用 canonical SMILES 也相同；
- gold 在 mean 合法队列的 0-based 位置为 **27–127**，在 Ranker 合法队列退化为 **131–764**。

因此，这 118 例的直接瓶颈不是 prefix 已把目标剪掉，也不是 SMILES/Kekulé 别名错误地合并了目标，而是**完整编辑组合的表达、评分与合法候选选择**。

现有增量尾池保护实现见 [coverage_beam.py:328](../mechgen/p3/coverage_beam.py#L328-L398)。它是后备方案和对照，**不作为本设计继续扩大、调参或替代的化学正确性依据**。

### 0.2 目标

在**保留原 prefix、completed-Δ 来源、合法化规则、状态签名和候选池上限**的前提下：

1. 提高合理 full-Δ 的联合表示能力，特别是**多个键、端点、键阶以及电荷/自由基/H变化的组合关系**；
2. 用与推理同源的合法困难候选，训练候选集合内的排序，而不是只学易区分负例；
3. 在完整步骤覆盖、各键编辑数、first-step、new-bond 及非 new-bond 等各类别上，相对原 mean 与原 Ranker 取得可复现、代价可解释的改进；
4. 提高正确下一状态在候选池里的 presence，并同时改善 scorer 的 hit@k，不把所有低分候选简单堆进池尾。

### 0.3 非目标

- 不修改当前 raw edit 枚举、prefix beam 或化学动作空间来掩盖 full-Δ 排序缺陷；
- 不恢复 canonical-SMILES 去重，也不合并不同 `next_state.signature()`；
- 不放宽价态、电荷守恒、原子引用或合法性检查；
- 不因 `gold_bond_changes==3` 在推理时切换到另一条专用兜底路径；
- 不自动部署最少步 smoke 的 CoverageRanker prefix 权重；
- 不把“合法可执行”解释成“化学机理一定合理”；
- 不把候选池覆盖提升当作完整多步机理、P4 路径、终止或 P5 箭头成功。

## 1. 复用现状与明确边界

### 1.1 现有可复用部分

| 现有设施 | 复用方式 |
|---|---|
| [ranker.py:28](../mechgen/p3/ranker.py#L28-L46) | 保留原 `edit_proj`、三视图池化与原候选嵌入作为基线特征。它当前主要以触碰原子的节点编码均值与规模统计构成候选特征。 |
| [coverage.py:35](../mechgen/p3/coverage.py#L35-L128) | 借鉴 `score_many` 的输入检查、样本索引、current 节点查询、有限标量约束和扩展分数头初始化。 |
| [coverage.py:340](../mechgen/p3/coverage.py#L340-L412) | 复用 `g_t`/`cur_keys` 一致性检查、真实 `execute_candidate` 重建、无效签名与 gold-state 负例排除。 |
| [coverage.py:415](../mechgen/p3/coverage.py#L415-L478) | 复用 full-info-NCE 的基本含义：在同一反应步骤的完整候选内，让 gold 状态排序优于合法竞争状态。 |
| [train_coverage.py:60](../mechgen/p3/train_coverage.py#L60-L117) | 复用原子写、训练参数白名单、有限 loss/梯度、优化器实际更新检查、epoch 级数据顺序和严格 resume 模式。 |

### 1.2 不应当机械复用的地方

1. **不能直接把当前 prefix head 当作问题已经解决**。它主要增加 14 维电荷/新键/深度统计，并没有显式为每一个键变化提供端点和旧→新键阶的联合表示。
2. **不能仅仅继续按原分布训练 epoch**。如果高分困难候选几乎不参与训练，增加普通训练轮次未必改善目标错误排序。
3. **不能把 prefix 的约束直接放到 full-Δ**。prefix 子集不必电荷平衡，完整 Δ 仍需满足真实完成和合法化契约。
4. **不能修改旧 checkpoint 或覆盖其含义**。本设计保存新的 head 和配置，原模型用于初始化/特征/对照，历史固定结果仍为可读证据。

原 Ranker 的 `forward` 中，键变化遍历为 `for (i, j, _o)`，其 candidate-embedding 主要把端点节点索引加入被触碰节点的均值，键阶 `_o` 没有被直接嵌入。这是本设计优先补齐的**结构性信息缺口**，但并不宣称它解释了全部机理预测错误，训练分布同样是待验证因素。

## 2. 总体架构

```text
冻结 Encoder / proposer / raw-mean prefix（保持信用）
                      │
             同一唯一 completed Δ 源
                      │
          ┌───────────┴────────────┐
          │                        │
  原 Ranker / raw_mean        new FullDeltaScorer
  （对照与困难采样）             │
          │              原子变化 token
          │              键端点、旧键阶→新键阶 token
          │              电荷/自由基/H补偿变化
          │              电荷守恒、编辑数量等统计
          │              小的集合编码 + 全局三视图
          └───────────┬────────────┘
                      │
             原 rank → 合法化 → signature 去重
                      │
                固定候选池（≤128）
                      │
          分类型 presence / hit@k / costs / gain-loss
```

核心原则：**只将 scorer 替换为具有同签名 `score_many(enc_out, items)` 的新评分器，其他生成器和验证链路不变。** `next_state` 仅用于合法性/评价，不是让模型事后读取标注中间态的捷径。

新项目拟添加（以下是**计划文件，尚不存在**）：

```text
mechgen/p3/full_delta.py
mechgen/p3/train_full_delta.py
probes/build_full_delta_hardset.py
probes/test_full_delta_representation.py
probes/eval_full_delta_paired.py
```

旧 [coverage_beam.py](../mechgen/p3/coverage_beam.py) 默认 `raw_mean`/`model` 路径不改；新尾池保护也不自动转为默认。新 head 的 `score_many` 必须可以直接交给现有的 score-then-apply 末级。

## 3. 输入与几何约定

### 3.1 输入白名单

每个候选的输入仅允许：

```text
sample     当前 enc_out 中的局部样本号
 delta     C.Delta，当前 full-Delta 动作
 g_t       当前反应图 C.Graph
cur_keys   与当前图原子和 node_h 对应的原子键列表
eos        必须为 True
```

禁止向 `score_many` 传入：

- `gold_delta` / `gold_next_sig` / `gold_next`；
- “这是退化训练例子”或“这是三键 gold”的辅助门控；
- 由 gold 反推或注入的候选；
- 用 canonical-SMILES re-canonicalize 后额外构造的目标布局。

生成阶段使用的产品视图是允许的既有输入。gold 下一中间态只在**离线标注、抽样标签、评分与错误分析**中使用。

### 3.2 原子键映射

- 对 batch 中的局部样本 `s`，按当前 `node_view==0 && node_sample==s` 取 current 节点；
- `len(h_current)` 必须等于 `len(cur_keys)`；
- `set(cur_keys) == set(g_t.atoms)`；
- 创建 `key -> local index` 时，**保留当前 keys 的明确顺序，不按字符串排序改变节点索引**；
- 缺失原子/键引用必须显式报错或记录排除原因，不能填入伪造旧价态或新状态。

### 3.3 动作范围及排除记录

第一阶段沿用当前 `validate_delta` 与 `K.unsupported_actions` 语义：

- 只支持已被 proposer 和动作允许集合支持的 bond-order、charge、radical、n_H 等变化；
- `max_actions=8` 不变；
- `bond_order` 使用当前允许的离散值（0/1/2/3）；
- add/remove atom、chiral/isotope/stereo/directional-bond 没有明确支持时，标注排除原因，不偷偷映射成普通键变化；
- 对 gold 的支持状态、引用、执行合法性与目标签名匹配情况**逐项记录**，不得静默丢弃后再把分子覆盖率上报为改进。

## 4. full-Δ 联合表示设计

### 4.1 原子变化 token

对每项 `(key, new_charge, new_radical, new_nH)`，显式形成：

```text
atom_token = MLP_atom([
  h_key,
  old_charge, new_charge, new_charge - old_charge,
  old_radical, new_radical, new_radical - old_radical,
  old_nH, new_nH, new_nH - old_nH
])
```

其中旧值只在 `g_t` 上查找，新值只从当前候选 Δ 读取。对于原值/新值，推荐规范化数值或受约束的小 embedding 表，而不是随意化学等价规则。

token 需要涵盖**补偿关系**：键连接关系改变时，为什么该原子的电荷、自由基数或 H 数同时发生变化，不能只靠总体 charge_sum 推断。

### 4.2 键变化 token

对每个 `(i, j, new_order)`：

1. 取 `(u, v) = sorted((i, j))`，使无序键具有规范端点顺序；
2. 读取 `old_order = g_t.bonds.get((u, v), 0)`；
3. 显式编码：
   - 旧键阶 one-hot（0/1/2/3）；
   - 新键阶 one-hot（0/1/2/3）；
   - `is_new_bond = old_order == 0 and new_order > 0`；
   - `is_deleted = old_order > 0 and new_order == 0`；
   - `order_delta = new_order - old_order`；
   - 两端 h、端点原子变化信息（或非变化标记）。

首版可采用带基本对称性的端点构造：

```text
pair_h = [h_u, h_v, h_u + h_v, |h_u - h_v|]
bond_token = MLP_bond([pair_h, old_order_onehot, new_order_onehot,
                       pair_atom_edit_features, flags])
```

注意：

- 交换键端点描述顺序不应改变规范化候选；
- 同一端点改变新键阶，必须改变**联合 token 输入或未经 gating 的联合特征**；
- “当前图中本来没有键”（`old==0,new>0`）不能被误当作删除；
- 当前图中已经存在的普通旧键（`old>0,new==0`）不能被未知引用掩盖。

### 4.3 集合编码

首版建议 **小型 DeepSets，而非先扩展成大 Transformer**：

```text
z_delta = concat(
  mean(atom_tokens + bond_tokens),
  max(atom_tokens + bond_tokens),
  可选的小 attention pooling
)
```

再加入：

- 原子/键变化数量与总数；
- 新增键数、删除键数；
- 电荷变化总量与绝对值；
- 电荷/自由基发生变动的原子数；
- `na + nb`、`na / nb` 等已有、可解释的辅助统计。

部分统计可复用 [prefix_feature_values](../mechgen/p3/coverage.py#L131-L181) 以 `eos=True` 的形式，但**这些统计不能替代上面的具体原子/键 token**。

### 4.4 分数头及增量初始化

拟设首版：

```text
x = concat(
  pool(G_t), pool(G_0), pool(G_target),
  legacy_candidate_embedding,
  z_delta
)
score = joint_score_head(x)
```

- `legacy_candidate_embedding` 复用已有 `edit_proj`，允许保留均值节点表示的对照信息；
- `joint_score_head` 以原 `ranker.score` 为起点扩展输入维度；旧部分复制权重；
- 新增联合特征列初始化为 0；输入 scale 初始化为 1，避免联合门控和新列同时为零导致之前遇到的“双零”鞍点；
- 原 Encoder、proposer/raw-prefix 冻结，只明确开放 joint representation/joint score block 的训练权限；
- 当前原 Ranker/checkpoint 保持独立，比较基准不能被本次优化悄悄改变。

冷启动时应验证：**在同一原 Ranker 适配器接口和输入上，新头初始输出与旧接口一致（预期差值为 0）**（仅在同一条接口语义与数值路径下验证，不把 batch 变化的浮点小误差放宽成新的容差）。

之后必须检查：

- 联合特征列得到非零更新；
- 反向传播有限；
- optimizer step 后参数真实更新；
- 未训练出只是把原 Ranker 复制一遍、而联合分支始终不发生作用的伪改进。

这些检查可复用已有 Coverage 训练脚本的实际权重更新核查逻辑。

## 5. 数据契约、来源与困难候选采样

### 5.1 训练集分区

- 仅使用 `train` split 训练；
- 依据训练缓存的 manifest、vocab hash 和来源 checkpoint 验证；
- **把已诊断的 val 118 例完全排除在拟合、困难采样、参数搜索之外**；
- 按完整反应链划分 train/dev/holdout，避免同反应相邻中间态串组；
- 记录全局 `cache_index`，不能使用 worker 局部 `sample_i` 代替全局身份；
- 记录反应 `chain_id`/step，同时保留 cache index 到分工的来源映射；
- dev 只用于本次阶段选择；holdout 在表示、负例策略、训练超参数与尾池策略冻住后才启用。

### 5.2 建议的分块记录结构

```json
{
  "schema_version": "p3-full-delta-hardset-v1",
  "split": "train",
  "source_cache_index": 12315,
  "chain_id": "...",
  "step": 2,
  "model_inputs": {
    "g_t": "...serialized graph...",
    "inputs": "...original generation inputs only...",
    "cur_keys": ["m1", "m2"]
  },
  "diagnosis": {
    "direct_gold_delta_in_completed": true,
    "gold_apply_valid": true,
    "gold_signature_in_legal_completed": true,
    "completed_unique": 0,
    "legal_completed": 0
  },
  "candidates": [
    {
      "delta": "...serialized full delta...",
      "delta_key": "...canonical edit key...",
      "next_signature": "...actual checked next-state signature...",
      "ranker_score": 0.0,
      "raw_mean": 0.0,
      "mining": "top_ranker"
    }
  ],
  "labels": {
    "gold_delta": "...training-only label...",
    "gold_next_sig": "..."
  }
}
```

严格分开：

- 传给生成器/Encoder/Scorer 的 `model_inputs`；
- 真实执行得到的 `diagnosis`;
- 只有训练损失和错误分析才可读取的 `labels`。

`delta_key` 用于编辑集合去重，`next_signature` 用于状态去重/正例排除。它们不是 canonical SMILES 的同义词。

### 5.3 同源候选检索流程

每个用于 A2 的训练步骤：

1. 用原 prefix 构造唯一 completed Δ；
2. 用原 Ranker 与 raw-mean 对完整 Δ **先打分、再排序**；
3. 根据**推理时可得的信息**选入候选短名单；
4. 对短名单逐个真实 `K.execute_candidate`，实际验证和读取终态签名；
5. 只有完成执行检查后，才依据 gold 目标签名拆分正负例与计算诊断指标；
6. 计算 `completed_unique`、合法化次数、非法排除数和来源 hash。

必要时，为判断 gold 的别名路径是否存在，诊断可以对全部 completed 做执行合法化，但应逐条记录成本。**诊断中的全量合法化成本不能当作正式 score-first 生产的 128 候选末级成本。**

### 5.4 困难候选选择

首版建议每个步骤保留最多 **32 个竞争候选**，配额配置化，并在 dev 前固定。来源可包括：

| 来源 | 建议起始配额 | 含义 |
|---|---:|---|
| 原 Ranker 头部合法候选 | 约 12–16 | 模型当前最容易误认为比 gold 更好的竞争状态 |
| 原 mean 头部合法候选 | 约 4–8 | 通常 prefix 认为有概率的竞争状态 |
| 相同/相近编辑规模、键数或原子变化形式的候选 | 约 4–8 | 强迫模型学习端点、键阶、原子补偿的细节 |
| 稳定 seed 抽取的其他合法候选 | 约 4 | 保留分布广度，避免只剩少数老牌负例 |

上表是不同挖掘来源的起始配额，**不是相加后可无限扩张的名额**。统一去重、合法化后按预注册的优先级取总量至多 32 个竞争候选；重叠候选不重复计入，亦不因合法化失败把该上限放宽。

实施时应：

- 先按规范 Δ key 去重，再按状态签名去重；
- 实际执行非法候选项不得进入训练竞争集合；
- 对每个状态签名，只保留按事先明确的模型分数或 selection rule 选定的代表；
- 与 gold signature 相同的候选**不能作为负例**；
- 同 gold signature 可以来自替代目标等价的 Δ，不能误称其为 gold Δ；
- 原 Ranker score 与 raw-mean 用于**采样和对照**，首版不直接作为新 head 的主导输入，防止新 head 退化为旧分数拟合器。

### 5.5 正例与不可用样本

用于此次 full-Δ 排序训练的样本须满足：

1. gold Δ 在现有动作范围内可表示；
2. gold 的执行合法且输出签名与训练标记一致；
3. 在该步骤的真实生成候选中**确实存在合法、签名对应的状态**；
4. 至少一个与 gold 签名不同的合法竞争候选。

只有 gold 状态缺失于生成源时：

- 记录为 `prefix_or_enumeration_missing`；
- 分流到 prefix/edit 覆盖诊断；
- 不通过“训练和推理一律把 gold 强制塞入 pool”掩盖该缺陷。

若直接 gold Δ 不在 completed、但另一个合法 Δ 能产生相同签名，按状态身份保留其正例性质，并在记录中明确区分 `state_present` 与 `exact_gold_delta_present`。

其他合法候选是“非标注 next-state 的竞争候选”，**不是自动成立的劣质/不可能化学机理**。

## 6. 训练目标与分阶段消融

### 6.1 首选损失

首版以每个步骤为一个独立候选集合：

```text
正例：gold next-state signature 对应的候选（或其合法等价路径）
负例：所有其他不同目标签名的合法候选
L_step = CE(score([positive, negatives]), target=positive_index)
```

这与当前 `full_info_nce` 的基本语义一致，可以直接复习其合法候选排除方式，而不必另造 softmax 接口。

优先使用此 **listwise full-Δ ranking loss**，理由：

- 每个步骤权重不随合法候选总数任意放大；
- 更直接对应“在一个真实候选集合内把正确下一状态排上去”；
- 高分竞争候选必须被有效区分，而不是仅仅不与大量容易负例混淆；
- 同一目标签名的候选可以正例归组，而非互相作为负例。

首版不把困难 pair、prefix loss 和多任务超参数一起加入。除非 listwise 已验证不足，再考虑添加明确的 top-rival margin 或 pairwise 辅助项。

### 6.2 三组核心对照

| 组 | 表示 | 负例来源 | 训练目标 | 目的 |
|---|---|---|---|---|
| A0 | 原 Ranker | 不重训 | 原结果 | 冻结基线，不被改动 |
| A1 | 新增 full-Δ 联合表示 | 原 train-cache 中传统合法候选 | full-info-NCE | 单纯检验表示修复 |
| A2 | **与 A1 相同的表示与容量** | 同源 raw-mean completed + 困难候选 | 同一种 NCE | 检验困难采样独立增益 |

注意：A1 不能声称已经使用 A2 的生产同源困难负例；它反映原有训练缓存分布。A0/A1/A2 的来源、特征、样本数和可重复 seed 都要进入 manifest。

可选的 A2+尾池保护只能作为后面的独立配比实验，保持至少一个固定 K 的对照，**不是启动时自由搜索 K**。

### 6.3 梯度与参数更新约束

- 冻结 Encoder 与 proposer，确保生成源不因此次 head 训练漂移；
- 初版只开放 joint-representation / expanded score head 及明确注册的参数；
- 沿用 `grad_clip=5`、局部 epoch RNG 和严格 epoch-resume 的可复用设置，但把这些作为配置而不是结论；
- `requires_grad=False` 的参数必须检查没有梯度路径残留；
- 出现 NaN/Inf loss 或梯度即停止，不能把 loss 置零后跳步伪装成正常训练；
- 跟踪非零梯度、实际参数变化和新联合列的 `nonzero_count`；
- 分别记录 `valid_optimizer_step` 与原始批次数，避免算“空样本”或“没实际更新”的轮数。

### 6.4 Smoke（冒烟）只做工程正确性，不做效果宣传

推荐的最小顺序：

1. 少量训练记录检查生成源、正负候选、输入/签名；
2. 做例如 **8 个验证性优化步 + 4 步 resume** 的可重复流程，以核对实际更新和续跑；
3. 再用预先固定且按反应链隔离的 dev 集评估 A0/A1/A2。

此处“8+4”只是工程调试预算示例，不是能证明生产效果的训练轮数，也不是预获取的训练授权。

## 7. 必过的正确性和反事实测试

### 7.1 结构与输入

- 交换无序键的端点，解析后使用同一规范键；
- 同一完整 Δ 的编辑列表置换不应改变意图；在统一 CPU 数值路径下规范 token 顺序后对照输出；
- atom、edge 两种变更同时出现时，token 类型尚可区分；
- gold/reference/view、`cur_keys` 和 `node_h` 索引保持一致；
- 改变候选列表的 `sample` 时，不跨 batch 采样引用到另一反应图；
- 空集合或不完整 prefix 不作为 full-Δ 训练正例。

### 7.2 信息保持反事实

1. **只改新键阶**：同端点 1↔2、2↔3，联合 token/未门控特征应发生变化；
2. **新建键与删除键**：`0→1` 与 `1→0` 不得被分辨成相同操作；
3. **不同端点配对**：在相同电荷/统计下更换连键原子，联合输入必须保留配对差异；
4. **补偿变化**：相同键变化、不同原子电荷或 H 补偿时，状态描述不能被合并；
5. **目标签名误排除**：与 gold signature 相同的合法候选不能当负例。

对于初始化时新联合列权重为零的情况，**不能强行要求所有 counterfactual 的原始分数在训练第一天已经不同**。应先检验联合特征和梯度通道实际可用，再用训练后的模型看判别结果。

### 7.3 接口和化学约束复核

- `score_many` 返回 `[M]`，数值有限；空输入输出空张量；
- 未通过 `K.execute_candidate` 的候选不作为最终合法候选；
- 单 current 图的合法化缓存不得跨反应步骤或跨 `g_t` 复用；
- 新 head 替换 scorer 时，必须与对照共用同一 completed 源；若不能共享同一对象，则逐项溯源证明输入/状态一致，不能用“高度同源”代替验证；
- 对原始 `raw_mean` / `model` 路径仍运行原生控制；
- 新生成池仍≤128，并严格按 `next_state.signature()` 去重；
- 观察是否存在“prefix不可用”被悄悄计入评分器分母的情况。

## 8. 评测框架

### 8.1 主指标

按**同一 cache-index、同一 raw-prefix、同一 completed 源**做配对比较：

```text
A. next-state.signature 是否进入合法 ≤128 pool
B. pool 内 gold 的 hit@1 / hit@5 / hit@10
C. ranker合法序列中的 gold 排名及分位点
D. 新旧选择各自的新增与丢失，不能只看平均净变化
```

同时报告：

- `completed_unique`、实际合法完成数；
- `scored_completed`、真实 `apply_checked`、合法化 cache hits；
- prefix 构造、score、apply、序列化时间；
- 进程工作集峰值和分块缓存规模。

### 8.2 必看分层

1. 全部样本；
2. `bond_changes=1/2/3/4/>4`；
3. 有无新键；
4. first-step 与后续步骤；
5. 原 delta_size=4/6 等相关规模；
6. gold直接存在、仅状态经其他Δ存在、缺失于 completed 的单独组；
7. 118 个已诊断退化样本仅作为**附加误差分组**，不将其恢复数作为唯一训练或上线目标。

特别提醒：原 Ranker 对一、二键编辑已有明显提升。一个改进若仅修复少量三键样本、却吞掉一、二键的群体收益，不能称为整体改进。

### 8.3 统计与配对

继续复用旧审计的配对 bootstrap、log-domain 精确 McNemar 和同一 index 的配对重采样方法：

- 不允许把两条不同的 RNG index 应用到 mean/new head，造成伪配对；
- 分母必须分别给出全步骤数、gold状态可达数、合法候选数；
- naive val 的筛选、已知 118 失败组的拆分以及 dev 调参历史必须披露；
- 小样本 smoke 只报描述性结果，不画统计推广结论。

### 8.4 投产前最低门槛

以下为**预先约定的验收方向，不是已满足的结果**：

- gold 可达时，新 head 的总体 covered@128 不低于原 mean；
- 相对于 Lite-0，不在一到两键强势分组显著丢失原增益，具体容差应在 dev 前固定；
- 完整三键组改善，不能只恢复已知 118 失败漏斗里的例子；
- 新 head 的 hit@k 与 pool presence 分开验收；
- 由此引发的真实推理成本、峰值内存、每个候选的打分复杂度留档；
- 全量 val 结果和配对证据满足后，才能决定是否与尾池混合、替代或继续保留旧默认。

如果不达到这些目标：**不进入 P4/P5 新开发，不把候选覆盖换成完整机理成功宣传，优先回查表示/困难训练/数据分布是哪一环失效。**

## 9. 资源、缓存和续跑设计

### 9.1 内存预算

硬约束不变：**总内存不超过 10 GiB**。建议延用已经实测可行的控制：

- stream/lazy 记录选择，禁止一次性物化整个 val 或完整候选对象池；
- 单 worker 内存警戒约 1.75 GiB，多 worker 总承诺约 7 GiB，保留系统与父进程余量；
- 进程内存无法测量则**不启动长任务**；
- 每固定规模步骤记录实际 working set 与 peak，不只总结 batch-size；
- 对大图设置可审计的候选短名单和分块记录上限，非法/异常样本记入 skip 统计而非 full-list 保留。

### 9.2 特征缓存

首版不缓存所有 completed graph 的完整候选图。建议按 64–256 个反应/步骤分块：

- current `node_h` 和 three-view pool 缓存到少量、可复现、带 hash 的张量文件；
- 每图只保留一份节点表示，候选共享，不为每个 Δ 复制整张图特征；
- candidate Δ、规范键、真实终态签名、旧评分和挖掘来源按 JSONL/受控张量块写入；
- 分块必要时打包 ZIP，在校验读写内容后提供 manifest；
- 块大小便于有限驻留内存，避免传播一个大 Python list 保留所有图；
- dtype 默认 float32；若因磁盘需要引入 float16，必须单独记录精度对照，不能混称为同一条精确数值评估路径；
- 缓存 key 至少绑定 checkpoint、vocab hash、生成参数、cache-index/split 和 scorer 版本。

### 9.3 断点与重跑

- 每块有 schema-version、source-ID 区间、完整 hash、样本数、写进度状态和错误记录；
- resume 要求：**同一 checkpoint/data schema/参数/候选选择规则、严格连续连续 prefix**，冲突时拒绝拼接而非强行续算；
- 与此前 parallel-full-val 相同，worker 的 identity 用全局 cache-index，不把 worker-local ordinal 当全局 sample ID；
- shuffle 与候选采样使用局部 RNG 和明确的 epoch/步骤种子；不把调试随机状态污染生产生成器；
- 原子写 checkpoint，明确 RNG/optimizer/config/trainable params 与完成步数；
- 训练小 smoke 单独验证真实 8-step + 4-step resume，不把“文件存在”当 restored 成功。

## 10. 项目阶段和停止条件

### 阶段 D0：合同与基线冻结（先完成）

- 固定源 checkpoint、raw-prefix、pool=128、最大动作数、gold signature 含义；
- 固定按反应链划分的 train/dev/holdout 清单；
- 复现原 Ranker 的接口及原始得分/排名作为 A0；
- 产出 data contract、split manifest、失败分类映射。

**停止条件**：数据来自非法 split、同反应链泄漏、索引不唯一或生成不能复现。停止处理数据问题，不进入训练。

### 阶段 D1：困难候选和标签准备

- 实现 train-only 的同源候选收集与合法化；
- 核实每份 gold 的可达、合法与签名状态；
- 写困难候选来源、筛选原因和实际正负状态签名。

**停止条件**：gold 在 completed 内却签名/执行不合法；多个状态签名混淆；异步 ID 拼接不连续。

### 阶段 D2：联合 head 与反事实单元测试

- 实现 joint token + DeepSets + score_many；
- 原行为冷启动对照、EOS、同图缓存、limited pool、NaN/Inf 全部通过；
- 新键阶、键端点、键阶方向及原子补偿反事实通过。

**停止条件**：表示依然忽略新键阶/端点，或通过换 Kekulé 编排把目标对齐当成能力提升。

### 阶段 D3：A1/A2 小规模可训练性

- A1：新联合头，沿用旧训练候选与 NCE；
- A2：同一 head，切换同源困难候选，使用同一 NCE；
- 检查有限 loss/grad、实际参数更新、可重复 epoch-resume。

**停止条件**：联合分支没有学习、参数冻结没有生效、step 恢复后 optimizer/model 状态不相等。

### 阶段 D4：pre-registered dev 配对评估

- 完整报告 A0/A1/A2 的总体与各分组新增/丢失、presence、hit@k、代价；
- 选择胜者或明确不值得扩大训练；
- 尾池保护仅作固定选项比较，不与模型训练同时不断调参数。

**停止条件**：改善仅局限已知退化例子而严重损害其他键组，或整体低于 mean。原则上不启动大规模训练。

### 阶段 D5：全量 val 与投产决策

- 只对冻结的模型、采样和选择配置进行全量配对验证；
- 采用完整 41,745 步及其分组审计，不使用 worker-local ID；
- 复核 exact-replay、score/apply cost、signature、合法性、内存、恢复与源码 hash；
- 决定是否保留新 head、是否固定后备尾池，或回滚原默认。

### 阶段 D6：仍不足时的下一步

根据 dev 失败分类决定：

- gold 不在 completed：回到 prefix/edit 枚举问题；
- 联合表示无法挑开局部竞争：检查更多原子-键/反应中心局部图特征，必要时再考虑小型 Set-Attention；
- 困难候选训练只提升已见失败模式：重新审查反应链分区和数据覆盖；
- 多个合法状态都可能是合理路径：需要化学上定义多正例，而不是继续把其他路径统一当负例。

**不预先用扩大 prefix beam、扩 actions、换更大生成器替代这些定位。**

## 11. 工程与化学风险

### 11.1 “合法其他态”不是“化学不合理态”

本模型学习的是**与标注 next-state 的相对兼容性**。同一 reactants+conditions+products 也可能有其他合理机理路径。其他合法候选被当作负例，意味着“不是当前数据标注中间态”，不是该状态不稳定、不可达或机理一定错误。

若目标改为接受多条合理机理路线，需要：

- 独立标注可接受的路径或下一状态集合；
- 把这些路径作为多正例，或在 P4 搜索层评价其后续可达性；
- 不把“复制唯一数据轨迹”冒充“任何合理机理均正确”。

### 11.2 完整 Δ 打分不能替代电子/箭头审计

即使某组三个键、两个原子补偿得到正确 next-state signature，也还不能说明它应该被解释成哪一种协同电子转移、质子转移或逐步箭头。该问题仍保留给后续状态路径和箭头记账，不在联合打分器的“高分”里自行解释或补写。

### 11.3 过拟合风险

- 按 cache step 随机划分会泄漏相同反应链；
- 只看 118 个失败案例训练/调参会造成专门拟合该集合；
- 把原 scorer 排序当主输入，可能仅得到旧观测的校准器，学不到新的组合信息；
- 联合分支零梯度或零作用使新旧曲线看起来相近；
- 小 dev 上不断改 K、负例配额和联合层数，会把开发集也变成训练集。

都必须通过分区、冻结配置、控制组和逐例诊断避免。

### 11.4 状态及资源风险

- 早停/穷尽 execution 只为了挑 negative 容易被错误计为生产合法化成本；
- 将全部候选的 Graph 或 node_h 复制缓存会重现过去的 OOM；
- 把所有结果或 candidate array 放在内存再保存，会在完整 train/val 阶段失控；
- batch 候选的张量长度、key 映射或 sample ID 错位，可能得到高分但指向错误 atom 的响应式特征。

## 12. 交付物定义

实际开始实施后，各阶段必须生成下列**真实文件**，不能只有预期名字：

1. `data/.../split_manifest.json`：按反应链的 train/dev/holdout 与源缓存证明；
2. `data/.../hardset_*.jsonl`：合法候选、来源、rank、signature、label 隔离和分块 index；
3. `mechgen/p3/full_delta.py`：独立新联合 head，不覆盖原 Ranker；
4. `mechgen/p3/train_full_delta.py`：受限可训练参数、full-info-NCE、有限梯度和可复核 resume；
5. `probes/test_full_delta_representation.py`：结构、信息保持、负例排除和接口测试；
6. `data/.../A0_A1_A2_smoke.json`：只报告工程/训练正确性；
7. `data/.../dev_paired.json`：固定 dev 的配对指标、分层 gain/loss 与成本；
8. 若通过门槛：完整 val、源码 hash、模型 hash、审计报告与候选配置文件；
9. 未通过门槛：记录失败类别、最有信息量的反例和“不扩大训练”的判断依据。

## 13. 最小可行推进清单

按依赖顺序，先只做这些：

1. **冻结数据 split 与 A0 对照**，不放纵 val 118 进入训练；
2. **搭好 train-only completed/hard-negative 生成器**，清楚标明 full-Δ 和 prefix 的分界；
3. **独立实现联合表示**，先通过端点、键阶、补偿变化和源签名测试；
4. **继承原 Ranker 行为冷启动**，确认扩展头没有无意改变旧接口；
5. **A1 原候选训练 vs A2 同源困难候选训练**，保持其余条件一致；
6. **只在固定 dev 做配对评价**，达标后再讨论扩大训练或全量部署；
7. 必要时保留尾池为独立、关闭状态的安全网，不将其成败混成模型表达式是否有效的证明。

---

## 一句话设计结论

在保留当前 raw-prefix、合法化学和 128 候选预算的前提下，先把 full-Δ 的“**哪些端点发生了什么键阶变化、哪些原子进行了怎样的电子/H补偿**”表示完整，再用同源高分/相似编辑的合法竞争候选做集合排序训练；通过分离的表示与困难样本消融，判断这是否真的是可泛化改进，再决定全量训练和投产。
