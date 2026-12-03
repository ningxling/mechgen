# P3 固定缓存 128 基线与 CoverageRanker 交付报告

日期：2026-12-04

目标：**反应中与条件与产物 → 提出/选择下一中间态**，不是完整机理路径或电子箭头。

## 1. 本轮完成边界

两条工作线均达到本轮目标：

1. **固定缓存 128 基线已完成**：3 epochs、clean val/test 全量评估、按 val e2e hit@5 选出的 best、分层误差与可复用 checkpoint。
2. **CoverageRanker 已完成可训练架构与真实闭环**：完整 Δ 与 prefix 头、训练/保存/续训、raw-mean 与 prefix beam、真实小训练和推理审计；按用户允许的最小验收交付，未声称完成全量 coverage 训练或总体覆盖提升。

**本轮不晋升 P4。** 总体固定缓存候选覆盖约 45%，新 CoverageRanker 仍须在大样本、同预算、paired 对照下证实提升后才能进入路径搜索/终止验收。

## 2. 固定缓存与训练契约

| 项目 | 实际配置 |
|---|---|
| 初始权重 | `p3_trial128_best/ckpt_ep28.pt`，只作为 warm-start |
| d_model / MP 层数 | 128 / 4 |
| 动作 | bond_order / charge / radical；max_actions=8 |
| beam width / 最终 pool cap | 128 / 128 |
| top_edits | 96 |
| batch / epochs | 256 / 3 |
| 学习率 | cosine，最终 5e-05 |
| 缓存读取 | 有界流式 shuffle buffer=2048；不整缓存 preload |
| vocab hash | `3c24f31d08f31a7f` |
| cache proposal 标识 | 固定缓存、clean pool、无 gold 注入；训练/评估未中途改写 |

缓存完整性：train 335,580 steps / 168 shards / 169 files；val 41,745 / 21 / 22；test 41,961 / 21 / 22。此前已完成所有 shard 的哈希和结构审计，零重复、零结构错误。

**固定缓存基线沿用其原有候选生成缓存。** 后续 Kekulé 去重修复和新在线生成的 819 步 coverage 是另一组的模型/候选池/去重口径，不能回填、替代或与本报告的 45% 指标直接混比。

## 3. 训练历史与 best 选择

| epoch | train loss | 2000-val proposal | e2e hit@1 | e2e hit@5 | e2e hit@10 | 训练耗时(s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.1539 | 45.65% | 42.45% | 45.50% | 45.65% | 7448.3 |
| 1 | 0.1075 | 45.65% | 42.75% | 45.45% | 45.60% | 8569.6 |
| **2（best）** | **0.0931** | **45.65%** | **42.95%** | **45.60%** | **45.65%** | **9693.2** |

选择规则：clean val e2e hit@5；同分依次看 hit@10、hit@1、proposal、低 loss。不是默认取 last。

- 选中：`ckpt_ep2.pt`，发布名 `best_checkpoint.pt`。
- SHA-256：`9cfac4d8ca9f91b48ce91d6956234d51b9b36a96611e58fc60a93bf76effb354`。
- best 与 `ckpt_ep2.pt` 字节哈希相同，checkpoint 内含 enc/prop/rank/opt/sched/rng/cuda_rng/epoch。
- 三个 epoch 的 gold_hit/rank_used 都是 151,561、steps 都是 335,580，说明没有漏换成 trial 小数据，也没有在 epoch 之间改变缓存金标候选。

## 4. 全量 clean val/test 最终结果

| split | 样本数 | proposal recall | e2e hit@1 | e2e hit@5 | e2e hit@10 | MRR | 平均候选数 | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 41,745 | **45.29%** | **42.80%** | **45.19%** | **45.27%** | 0.4390 | 119.6 | 261.9 |
| test | 41,961 | **44.92%** | **42.38%** | **44.84%** | **44.91%** | 0.4352 | 119.7 | 273.5 |

这些是**单步 gold next-state signature 在固定 clean pool 中并按 ranker 排序的指标**，不是完整机理路径成功率。

### 命中时排序有多好？

以 e2e hit / proposal recall 计算“gold 已在候选池时的条件命中”：

| split | 条件 hit@1 | 条件 hit@5 | 条件 hit@10 |
|---|---:|---:|---:|
| val | 94.50% | 99.78% | 99.96% |
| test | 94.35% | 99.82% | 99.98% |

这只是条件排序分析，**不能当作总体 proposal recall**。它清楚显示：当前 e2e 上限几乎由 pool coverage 决定，不是继续增加 ranker 排序头训练就能轻松跨过的上限。

## 5. 分层误差与主要瓶颈

下列均为真实全量统计，括号中为 val/test；完整字段在 `eval_*_best.json`。

| 分组（val / test 样本数） | val proposal / hit@5 | test proposal / hit@5 |
|---|---:|---:|
| step=0（14,129 / 14,158） | 33.96% / 33.79% | 33.38% / 33.25% |
| step>0（27,616 / 27,803） | 51.08% / 51.02% | 50.79% / 50.74% |
| new bond=yes（30,973 / 31,218） | 34.67% / 34.53% | 34.28% / 34.18% |
| new bond=no（10,772 / 10,743） | 75.83% / 75.83% | 75.82% / 75.81% |
| Δ size=4（36,040 / 36,009） | 51.92% / 51.81% | 51.80% / 51.72% |
| Δ size=6（700 / 805） | 12.14% / 12.14% | 9.32% / 9.19% |
| Δ size>8（41 / 49） | 0 / 0 | 0 / 0 |
| bond changes=2（34,671 / 34,590） | 53.96% / 53.84% | 53.91% / 53.82% |
| bond changes=3（2,871 / 2,877） | 0.42% / 0.38% | 0.52% / 0.52% |
| bond changes=4（2,040 / 2,168） | 4.36% / 4.36% | 3.74% / 3.74% |

主要解释：

1. **首步更困难。** val/test 首步 proposal 比 >0 步分别低 17.12 / 17.41pp。后续真实机理生成必须先解决初始态化学键编辑覆盖，而不是只优化后续步。
2. **新增键是最大分层瓶颈。** 有新增键时，proposal 只有 34–35%，而无新增键约 75.8%；test 两者相差约 41.54pp。继续增大最终排序候选池不会自动创造缺失的新键和组合。
3. **大 Δ / 高键变化数覆盖很低，且小样本类别需谨慎解读。** 多键组合在 prefix 阶段丢失时，最终 Ranker 无法补救。Δ>8 的 0 命中与本任务固定 max_actions=8 一致，属于明确的动作上限/覆盖问题，不能算成 Ranker 排序错误。
4. **小候选池经常意味着更前置的生成缺失。** final pool 的多样性/扩大 cap 不能回填 top-edits 或 prefix 就已不存在的 gold。已有 top192、Gumbel 对照也未证明是可靠解药。
5. 当前 clean val/test 均为 original、stereo_gold=no；对立体化学新增标签场景不作额外泛化声明。

## 6. CoverageRanker：已完成架构与真实闭环，但不冒称最终性能

已提供可训练增量路线，而不是另起大模型：

- 复用 Encoder 与 Ranker 的完整 Δ embedding/edit_proj；
- 完整 Δ 与 prefix 统一经过可训练 `prefix_score`；
- 14 维 prefix 特征描述相容的集合组合、净电荷、键变化等；不把 prefix 当完整合法中间态；
- `feature_scale=1`、新 14 列权重=0：修复“双零导致特征永远不能学习”的问题，同时初始完整 Δ 仍近似严格等于旧 Ranker；
- full InfoNCE 与同 k 非 gold 前缀对照，负例排除 gold state；prefix 不提前强行电荷守恒，完整 Δ 最终才 apply_checked 和 next_state signature 去重。

### 已完成审计

| 项目 | 实测 |
|---|---|
| CoverageRanker 模型/标签/梯度/save/resume | **10/10 通过** |
| 真实 train-cache 小训练 | **3/3 通过** |
| coverage beam | **301/301 通过** |
| 原 strict 回归 | **10/10 通过** |
| 训练/续训驱动 | **5/5 通过** |
| 单遍评估与 metadata fallback（本地/节点） | **4/4 通过** |
| 最终两条工作线联合产物审计 | **PASSED** |

- 真实训练：16 条 train 样本，batch=4，初始 8 个 optimizer step + resume 4 个，finite loss、非零梯度、真实参数更新，resume 与 continuous 一致。
- 小训练后 feature_scale 与新增 14 列均离开初值，保存/加载没有伪造梯度或参数更新。
- 前 8 步 raw-mean beam 与 native 的 edit-id states、payload、Delta/signature/count 全等；gold 注入调用数为 0。
- 训练后真实 beam 已跑通，全部候选合法且无重复；score-before-apply 与 apply-first 在一个实测样例上签名相同，apply_checked 从 643 降为 128。

**尚未完成**：全量 coverage 训练、独立大样本 paired 覆盖提升证明、CUDA coverage 训练和 prefix 性能优化。小训练 loss 下降、少量样例的命中数或候选 Jaccard 变化，都不足以宣称总体化学覆盖率提升。当前 prefix 打分约 20s/步，不能直接承诺全量生成效率。

## 7. 可复核文件

### 固定缓存最终模型与报告
- `data/p3_full128_results/best_checkpoint.pt`：最终可续训模型；
- `data/p3_full128_results/ckpt_ep0.pt` / `ckpt_ep1.pt` / `ckpt_ep2.pt`：逐 epoch 原 checkpoint；
- `data/p3_full128_results/train_history.json`、`train_manifest.json`；
- `data/p3_full128_results/best_checkpoint.json`：选择规则/epoch/SHA；
- `data/p3_full128_results/eval_val_best.json`、`eval_test_best.json`：所有 overall 与分层结果；
- `data/p3_full128_results/pipeline.log`：真实训练与评估完成日志；
- `data/p3_full128_results/result_audit.json`、`probes/audit_p3_full_results.py`：联合验收结果与复审计器。

### CoverageRanker 与执行规范
- `data/p3_coverage_smoke/ckpt_ep2.pt`、`README.md`：下次 init_weights 的小型 coverage 架构 checkpoint 与说明；
- `mechgen/p3/coverage.py`、`mechgen/p3/train_coverage.py`、`mechgen/p3/coverage_beam.py`；
- `docs/CoverageRanker实施方案.md`、`docs/CoverageRanker进展报告.md`；
- `docs/P3覆盖率诊断.md`、`docs/DeltaComposer设计.md`；
- `docs/P3最终评估执行说明.md`：单遍指标计算、完整 val/test、缺 manifest 兼容与审计。

## 8. 完成标记、成本与下一步

- 实际管道已完成：`FINAL_EVAL_DONE` 与 `PIPELINE_DONE Fri Dec 4 04:39:38 AM CST 2026`；
- 训练、评估期间 memory.events 的 oom/oom_kill 为 0；
- 所有最终文件已下载到本地，best 的 SHA 与 epoch 已独立核验；
- 完整 val/test 使用单遍前向，与旧 val_metric 的 crosscheck 一致，limit=0；没有为赶机时删减最终样本；
- 未新增 GPU 租约或未经批准的费用。

### 建议的下一轮，而不是直接上 P4

1. 用独立 val 的同 pool/同预算 paired 协议评估已有 Lite-0：完整 Δ 复用 Ranker + score-before-apply，先量化收益和执行成本。
2. 再批量优化 CoverageRanker prefix 打分，在 raw-mean/native 对齐基础上评估 prefix 引导能否真正修复早剪枝。
3. 只有 paired coverage 与成本都过关，再决定完整 coverage 训练或 CUDA 扩展；化学动作空间改变需另行讨论，不能靠扩枚举或注入 gold 做“更高覆盖率”。
4. P4 的路径搜索、终止与 P5 箭头单独验收，不能把本轮单步 hit@k 当成已可生成完整机理。

## 9. 复核命令

```powershell
& 'D:\dsh vm工作区\.venv-ocr\Scripts\python.exe' -X utf8 probes/audit_p3_full_results.py
```

该审计检查：三 epoch 与固定缓存步数、best 选择/hash/模型结构、val/test split 和 pool cap、所有分层计数总和、clean hit 单调关系、管道完成标记，以及 CoverageRanker 的真实小训练/step/可学习 prefix 与 checkpoint 可加载性。