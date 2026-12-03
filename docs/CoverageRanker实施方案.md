# CoverageRanker 实施方案（今日目标：可训练模型 + 严格审计）

## 1. 目标、边界与两条工作线

### 工作线 A：当前固定缓存基线
继续既有 train/val/test 与 GPU 收尾，不热替换其模型/候选或评测口径。最终仍交付 best、完整 val/test e2e hit@1/5/10 与分层误差。

### 工作线 B：今日 coverage 模型
优先做 `CoverageRanker`：复用既有 Encoder、Ranker 的完整 Δ embedding 与动作枚举，仅增加 **Δ-set / prefix 组合兼容性头** 与相应 beam 接口。完成真实小训练、保存/续训、推理和严格审计；若时间/算力不足，至少交付可运行的架构与失败报告，不能宣称已得到高覆盖模型。

不把单步下一中间态覆盖等同于完整机理生成率；不进入 P5 箭头。

## 2. 固定化学与评测契约

- 动作仍为 `bond_order / charge / radical`；max_actions=8。
- 现有三视图 `G_t/G_0/G_target`、条件、ragged batch、CanonicalRankAtoms 原子顺序不变。
- gold Δ 只在标签/损失中使用；绝不能进入图输入或 clean 评测候选池。
- `apply_checked` 负责完整 Δ 的合法性与守恒。prefix 的部分组合允许电荷/价态尚未配平，不能提前误删。
- 最终候选按 `next_state.signature()` 去重，不按 RDKit SMILES 去重。
- prefix 正例表示“能完成 gold Δ 的一组编辑”，不表示该部分 Δ 本身就是完整或正确机理。
- 合法负例是覆盖学习对照，**不得称为化学不合理或非法机理**。
- 同 pool cap、相同动作上限时，还要显式报告 `scored_completed`、`apply_checked`、prefix 打分数，避免以扩大前置枚举冒充模型提升。

## 3. 模型：CoverageRanker（复用而不是重写）

### 3.1 复用部分

- 现有 `Encoder`，默认先冻结以减小破坏；`encoder.eval()` 且其参数 `requires_grad=False`。
- 现有 `Ranker.candidate_embed/edit_proj`，从正式 ckpt 加载。
- 现有 `Ranker.score`（4*d_model 输入）的全 Δ 排序能力，初始化新增的 prefix_score。

### 3.2 新 prefix_score

`prefix_score = MLP([pool(G_t), pool(G_0), pool(G_target), candidate_embed, scaled_prefix_features])`。

- 用 `deepcopy(Ranker.score)` 初始化，第一层扩为 `4*d_model + 14` 输入，保留旧权重，新增列初始化为 0。
- `scaled_prefix_features = feature_scale * prefix_features`。`feature_scale` 默认从 **1** 开始（或固定为 1），而**新增 14 列权重初始化为 0**。
- 因而加载时新增特征对输出没有任何贡献，完整 Δ 的输出仍必须与旧 Ranker 完全一致。禁止把“新增列权重=0”与“feature_scale=0”同时设为零：那会让二者梯度互相乘零，导致 prefix 特征永远无法学习。
- 必须额外审计：prefix_score 新 14 列在 loss 反传中收到非零梯度，并能在真实 optimizer step 后离开零。恢复 checkpoint 时仍按保存值加载，不覆盖历史配置。

新增 prefix features（14 维）：

1. charge_sum（新电荷-旧电荷）；
2. abs_charge_sum；
3. 新键数；
4. 正电荷变化数；
5. 负电荷变化数；
6. depth/max_actions；
7. eos_flag（当前状态是作为完整 Δ 还是 prefix）；
8. 是否同时含 atom/bond 编辑；
9. atom 数 / bond 数之比（0 若分母为 0）；
10. new_bond / bond 数之比（0 若分母为 0）；
11. 电荷改变的 atom 数；
12. 自由基改变的 atom 数；
13. 是否已有键被删除；
14. 是否有新键形成。

所有特征只从当前图与候选 Δ 计算，不依赖 gold_next graph。

### 3.3 统一评分 API

```python
score_many(enc_out, items) -> torch.Tensor  # [M], 与 items 一一对应
```

每个 item：

```python
{
  "sample": int,          # 在 enc_out batch 中的样本号
  "delta": C.Delta,
  "g_t": C.Graph,
  "cur_keys": list[str], # 当前 canonical 原子 key 列表
  "eos": bool             # True=完整Δ打分，False=prefix打分
}
```

`sample` 同时决定 node_h 范围、pool 三元组与局部 key→index。跨样本的原子/键不能混用。

### 3.4 输出与 masking

`score_many` 返回模型分数，不是合法性判断。用于 prefix 的非空 Δ-set 只作为集合打分；不得把子集直接 apply_checked 后称为合法中间态。

## 4. 训练数据与标签构造

### 4.1 来源

使用现有缓存中的：
- `g_t`（纯 graph）、`gold_delta`（仅标签）、`inputs`、`cur_keys`；
- clean `candidates`（仅取有效且 next_sig != gold_next_sig 的 Δ 作为对照，排除把 gold 自己打成负例）。

unsupported、超过 8 个编辑、或引用不存在原子的标签：**单列跳过原因**，不能伪造合法标签。

### 4.2 完整 Δ 对照

`p = softmax([score(gold), score(negative_1), ...])`，主损失 `-log p(gold)`。gold 在训练损失中的索引是标签，不是生成输入的指示位。

### 4.3 前缀/子集对照

- gold 的非空子集（可含 full 作为对照）；
- 每个正例子集大小 k 都匹配一个**同样 k 的非 gold 候选子集**；
- 找不到匹配时跳过该 pair，记录 skipped；禁止用“全长不同”的捷径让模型只学习编辑数量；
- 同一子集若与 gold canonical_delta_key 相同，也不得作为负例。

子集构造以 `dataclasses.replace` 保留其它 Delta 字段；保持原 action 字典与原子/键引用关系。采样 seed 由 chain_id/step/seed 决定，禁用 Python 全局随机状态。

### 4.4 prefix loss

对同 k 的正负子集：
`softplus(score(neg) - score(pos))`，并报告 pos>neg 比例；该比例只是训练诊断，不是最终 coverage。

默认冻结 Encoder；允许训练 Ranker.edit_proj、prefix_score、feature_scale。旧 Ranker.score 不作为训练目标，以防无意改写原评估器。

## 5. 推理与 beam

### 完整 Δ 选择（先做）
沿用已有 beam + 电荷补全产生 completed Δ，在完整集合上调用 `score_many(eos=True)`，再执行 apply_checked 与 signature 去重。区分：
- `apply_first=True`：全部完整 Δ 先执行、再打分；
- `apply_first=False`：先以模型给完整 Δ 打分，再只对入选/补足池的候选执行 apply_checked。

`apply_first=False` 时，用于模型 mask 的 `valid=True` 只是计算标志，不是合法性声明；最终池必须重新执行且有效。

### Prefix 引导（随后）
保持原 beam 宽度和 max_actions，按 prefix score 选择子集；不把 prefix 当完整中间态提前验电荷/价态。完成 Δ 后仍完整执行与去重。

必须提供 **raw-mean 模式**验证：探针内部 prefix 枚举/电荷补全/完成顺序与 native `gpu_beam` 的 edit-id 状态等价，才能将覆盖变化归因于模型而非搜索实现暗改。

## 6. 文件与交付物

- `mechgen/p3/coverage.py`：模型、prefix features、子集与配对、loss、score_many。
- `mechgen/p3/train_coverage.py`：缓存流式训练、历史、模型/opt/sched/rng 保存与新 epoch resume。
- `mechgen/p3/coverage_beam.py`：prefix/完整 Δ 选择适配与成本计数。
- `probes/audit_p3_coverage.py`：模型与标签不变量、batch/per-sample、loss、保存/续训等价。
- `probes/smoke_p3_coverage_train.py`：真实缓存小训练与 checkpoint roundtrip。
- `docs/CoverageRanker实施方案.md`：本规范。
- 小实验输出目录与 JSON，记录 seed、cache、vocab hash、init ckpt、配置、loss、skipped 与所有失败。

不覆盖已有 `mechgen/p3/propose.py`、`ranker.py` 或正在运行的远端生产脚本。

## 7. 严格审计清单

### 模型/数值
1. 加载时完整 Δ 的 `score_many == 原 Ranker.forward`（容差 1e-5）。
2. score_many 对 batch、单样本、多组同分子前缀返回形状一致，sample 不串线。
3. 交换 atom/bond 编辑顺序不改变分数（Δ 是集合）。
4. dropout=0 时同一输入两次一致；输入有 NaN/Inf 时显式报错，不静默传播。

### 标签/隔离
5. 生成视图不得含 gold_delta/gold_next/gold_next_sig；gold 仅在 loss 标签中。
6. 子集非空、顺序不改变 canonical_delta_key；gold 子集永不被用于 gold 输入生成。
7. 负例不得是 gold state，prefix 负例须同 k 且不与 gold 子集规范键相同。
8. unsupported/越界/缺失匹配 skip 都有显式计数；无有效 pair 时 loss 不得为 NaN，也不许冒充有效训练。

### 训练/保存
9. `prefix_loss` 可反传；梯度只到指定层，冻结 Encoder 不更新；一次真实 optimizer step 有非零更新。
10. 保存包含 `epoch/opt/sched/rng/cuda_rng/init_ckpt/config`；`init_weights` 只取模型权重，epoch/lr/optimizer 必须从新任务初始化。
11. 单线程下 `resume == continuous`（含 history），不允许恢复成旧 epoch 或旧 scheduler。

### 推理/成本
12. 生成后所有候选合法、无重复 next_state、pool≤128、计数完整。
13. raw-mean 探针路径与 native 至少对 8 个样本匹配 edit-id state / signature / count。
14. 同 seed 生成重放一致；gold 注入调用数=0。
15. `scored_completed`、`apply_checked`、`prefix_score_calls`、ms/步真实输出，缺一个即不通过成本审计。

### 真实小训练
16. 至少完成一个真实缓存小训练闭环（finite loss、梯度、保存、加载、短 resume）；保留 history 和测试日志。loss 降低本身不能作为 coverage 提升证据。

## 8. 通过与不通过的判定

### 今日架构/实现完成
以上所有审计通过 + 小训练保存/加载/短 resume 正常 + 文件/manifest/history 齐全。

### 可以宣称 coverage 有效提升
只能在同一 val 样本、相同 pool/动作预算/合法化/采样下，新的生成方式在 paired comparison 中可靠超过 baseline，并同时看到首步 coverage 与成本。单纯 loss 降低、候选更分散、列表更长、扩 pool/扩前置枚举都不作数。

### 不足/失败
任何 gold 泄漏、负例=gold、非法 prefix 提前判合法、计数缺失、resume 漂移都先停止并修复；不得改小样本、改阈值、改评测样本或注入 gold 来“通过”。

## 9. 后续扩展

在通过最小训练与审计后，按 Lite-0（完整 Δ 打分）→ prefix 引导的顺序评估。若 prefix 效果仍不足，才考虑更深的 set-attention 或短因果 decoder；不再以“模型更大”替代覆盖证据。全量训练/新租约仍需单独授权，不默认今日已具备全量结果。
