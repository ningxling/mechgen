# Lite-0 全量 val、并行续跑与分层验证报告

## 1. 最终结论

在 **41,745 个完整 val 步骤**上，保持相同 completed-Δ 源、pool=128、相同动作/化学合法化和 `next_state.signature()` 判定时：

- **候选池覆盖：62.08%（25,915）→ 67.26%（28,077），提升 5.1791 个百分点。**
- 配对新增命中 **2440**、丢失 **278**，净增 **2162**。
- 首步（step=0）覆盖变化为 **+8.53pp**。
- 但 **bond_changes=3 净减少 108 个命中（-3.76pp）**，因此不能把 Lite-0 当成对所有化学组合都更好的通用替代。

Lite-0 在这里只是**复用现有 Ranker 对完整 Δ 组合作出选择，再合法化入选者**。没有训练新的 prefix 模型、没有使用 CoverageRanker 小训练权重、没有改写 prefix beam，也没有注入 gold。

## 2. 数据、模型与执行口径

### 固定输入

- `best_checkpoint.pt`：epoch 2，SHA-256 `9cfac4d8ca9f91b48ce91d6956234d51b9b36a96611e58fc60a93bf76effb354`。
- `data/p3_cache_val_ep28_b128p128`：完整 val，vocab hash `3c24f31d08f31a7f`。
- `probe_p3_lite0_score_first.py` 原文件 SHA 由每个 worker 的 profile 固定核验；没有中途替换模型或化学动作。
- beam=128、top_edits=96、pool=128、max_actions=8。

### 两个对照

1. **mean-complete**：用逐编辑平均分选择完整 Δ；
2. **原始 Ranker + score-before-apply**：对同一 completed-Δ 集合使用原始 `Ranker.forward` 选择，随后只对入选/补足最终池的 Δ 执行 `apply_checked`。

适配器直接调用原始 Ranker，不使用覆盖模型新 head 的近似包装。控制样本中，适配器与原始 Ranker 的分数差为 **0**。内部 `valid=True` 仅是 Ranker mask，不是合法性声明；最终候选仍全部实际执行并通过 `apply_checked`，再按 `next_state.signature()` 去重。

### 评价是不是“机理已经生成”？

**不是。** 本报告的主指标是 gold 下一中间态 signature 是否进入合法候选池，属于单步 Pool coverage，而不是完整机理路径成功率、精确箭头归属或所有中间体的唯一正确路径。这里的 gold 仅用于生成完成后的比对/分层，不能用于选择、过滤或提前注入候选。

## 3. 总体与分层实测

### 总体

| 指标 | mean-complete | 原 Ranker + score-first |
|---|---:|---:|
| 命中步数 / 总步数 | 25,915 / 41,745 | **28,077 / 41,745** |
| 候选池覆盖 | 62.08% | **67.26%** |

- 绝对覆盖差：**+5.1791pp**
- 新增命中：**2440**；丢失命中：**278**；净增：**2162**
- paired bootstrap 95% CI：**[+4.9443, +5.4162]pp**
- paired bootstrap：5000 次，`seed=20261204`
- 大样本精确 McNemar 采用对数域计算，**log p = -989.718879**。JSON 中 `p=0.0` 是舍入显示造成的，**不能解读为概率严格等于零**。

这些统计描述当前完整 val 上的配对行为，并不自动证明对未知化学体系或完整机理路径的泛化。下一轮新评分路径也尚未在独立 test 上做正式验收。

### 关键分层：首步、新键与 Δ 大小

| 分组 | n | 新增命中 | 丢失命中 | Δ覆盖（pp） |
|---|---:|---:|---:|---:|
| step=0 | 14,129 | 1287 | 82 | **+8.5286** |
| step>0 | 27,616 | 1153 | 196 | +3.4654 |
| new bond=yes | 30,973 | 1831 | 47 | +5.7599 |
| new bond=no | 10,772 | 609 | 231 | +3.5091 |
| Δ size=4 | 36,040 | 1818 | 43 | +4.9251 |
| Δ size=6 | 700 | 5 | 2 | +0.4286 |

正向收益集中于当前最重要的首步与新增键集合，但 **no-new-bond 也有 231 个新增丢失**，不能将总体均值解释为所有具体机理均因联合 Δ 选择改善。

### 键编辑数：不能掩盖的反例

| bond_changes | n | 新增命中 | 丢失命中 | Δ覆盖（pp） |
|---|---:|---:|---:|---:|
| 1 | 2011 | 607 | 115 | **+24.4654** |
| 2 | 34,671 | 1818 | 43 | +5.1196 |
| **3** | **2871** | **10** | **118** | **-3.7618** |
| 4 | 2040 | 5 | 2 | +0.1471 |
| >4 | 152 | 0 | 0 | 0 |

`Δ size` 是总 atom/bond 编辑数，`bond_changes` 单独统计键编辑条数，二者不是同一个分组。

**bond_changes=3 的 10 个新增与 118 个丢失，是当前最重要的失败信号。** 它说明完整 Δ 重新选择对某些复杂多键组合会主动挤掉本来能够进入池的目标状态。当前还不能仅凭汇总表把它归因于 prefix 剪枝、Kekulé 布局或化学不合理组合；必须查具体 Δ 和状态差异。

>4 与 Δ size=6 的零/小幅数字不应被解释为那些组合已被解决。此处仅是实际分层计数，也不是没有失败样本的抽象统计推断。

## 4. 计算成本与内存实测

### 每步实际工作量

| 成本项目 | 全量 val 实测均值 |
|---|---:|
| raw_completed | 1534.88 |
| completed_unique | 1245.89 |
| Ranker 完整 Δ 实际打分数 | **1245.89** |
| mean 路径 apply_checked | 128.11 |
| **score-first 路径 apply_checked** | **129.38** |

因此 `score-first/raw apply_checked = 1.00988`，仅约 **+0.99%**。

没有把最终 pool=128 错当成前置打分规模：约 1246 个 completed Δ 真正经过 Ranker，但大多数只接受完整 Δ embedding/打分而不是先各自创建和验证化学终态。这是避免上千次合法化调用的实际原因，不是减少必要的最终合法化。

前 16 个控制样本也额外验证了 `apply_first=True` 与 `apply_first=False` 的最终 signature 和数量完全一致；该控制组的 apply-first 平均执行次数为 1174.5。该数与主 819/全量方法平均不能直接混用。

### 时延（CPU 单线程、实际计时器）

| 阶段 | 平均 ms/步 | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| 共享 prefix 与 completed 构造（两者共用） | 69.26 | 44.06 | 169.75 | 360.67 |
| mean 合法化/去重收尾（raw finalize） | 91.24 | 36.00 | 121.64 | 266.76 |
| Ranker score-first 收尾（model finalize） | **152.43** | **83.55** | **284.85** | **469.68** |

收益不是“零算力成本”。完整 Δ 评分使候选收尾均值增加，并且样式/图大小会影响极端时延。报告的 `model_ms` 是按每步一个方法计的；共享 prefix 等共同工作另行单列，避免因共享枚举而暗中放大其中一路的优势。

历史 819 步旧小网格中的耗时与本全量报告不能混为同一分布的采样均值。这里采用的是 41,745 步的实际计时分布。

## 5. OOM 修复与并行续跑

### 已确认的内存修复

原先的全量 selected-record 物化会一次保留全部 graph/dictionary，用户随后报告进程 OOM。该方式已停用，改为**惰性流式迭代**，只保留索引与当前记录，并加入真实进程内存测量与保护线。

实测阶段结果：

| 验证 | 峰值工作集(MB) |
|---|---:|
| 全量流式选择 41,745 步 | 238.28 |
| 64 组原/流式选择器输入、Graph signature、网格元数据一致 | 285.73 |
| 256 步真实 Lite-0 预运行 | 374.14 |
| 128 行断点续跑到 256 行 | 301.74 |

逐条 819 步结果与检查点 hash 均复核过，不能使用已停止的全量物化方案规避内存问题。

### 父进度与四路分片续跑

保留的单线程有效前缀为 **16969 步**（完整 cache_index 0–16968），源 checkpoint `data/p3_lite0_fullval_parent_checkpoint.jsonl` 的 SHA 为：

`FDE4499515FA36DE3616B6215B04AFB04560EEAB9926BA39BF23D1F57816FB1B`

然后按 `cache_index mod 4` 分成四路，只继续尚未完成的记录，不改写父快照。worker 的目标记录数分别为：

- w0=10437、w1=10436、w2=10436、w3=10436，合计 **41,745**。
- 每路都有 `start=worker_id`、`stride=4`、`limit=ceil((41745-worker_id)/4)`。
- `sample_i` 是 worker 内部枚举序号，**cache_index 才是全局样本身份**；合并时严格使用 cache_index，保留 worker 本地 ordinal，不能将二者混为一谈。
- 前 8 个 native 对照与前 16 个 apply-first 对照在历史中被保留；worker 级控制样本为 native=2、apply-first=4，使合并后的对应集合一致。

单点双进程对照已验证相同输入下 graph/edit source、beam states、completed source 和 raw/model/replay candidate signature hash 一致。没有据此虚构“全量所有 activation 都与旧单进程逐位相同”的保证；完整合并则以全局 cache_index、计数、profile 和 hash 完整验收。

### 实际内存、耗时和总预算

| Worker | 实际主处理秒数 | 峰值工作集(MB) |
|---|---:|---:|
| 0 | 3976.9 | 346.77 |
| 1 | 3979.1 | 345.18 |
| 2 | 3986.2 | 335.82 |
| 3 | 3977.0 | 341.00 |

- 每个 worker **仍为单线程**，上限 1.75 GB。
- 四路的独立历史峰值之和为 **1368.77 MB（约 1.34 GiB）**。这是保守上界，**不是精确同时刻峰值的测量值**。
- 并行组预算为 **7 GB**，低于用户要求的 **10 GB**。所有完成 worker 的 profile 都标明成功、内存限制和函数指针恢复。
- 没有新增 GPU 租约、额外 GPU 费用或新的模型训练。

## 6. 验收与产物可复核性

合并器与审计器已经完成以下实际校验：

| 检查 | 结果 |
|---|---|
| 完整 val cache_index 并集 | **41745 个连续、互不重复的 index** |
| 代码/模型/分片 hash | 全部与冻结值一致 |
| parent 快照 | 保持稳定；concat 不篡改旧历史 |
| 每步 scored_completed 与 completed_unique | 一致 |
| 每步 model apply_checked | 不超过 completed_unique，且不是 pool 大小替代成本 |
| pool | ≤128；最终合法化与 signature 去重仍执行 |
| native 对照 | 8 个一致（由顺序历史和分片来源构成） |
| apply-first 对照 | 16 个一致 |
| replay | **41745/41745 一致** |
| 原 Ranker.forward 与适配器误差 | **0** |
| 大 discordant 配对统计 | 对数域计算，与原 819 步定义/bootstrap 一致；大整数不再溢出 |
| 并行组 profile | 真实四个 worker 的 mode、指向、memory limit 和恢复均一致 |

**内部统计 OverflowError 的处理：** 旧精确 McNemar 计算在大整数时出现 `int too large to convert to float`。修复为对数域稳定计算；再用原 819 步的 **39 added/2 lost、Δ=4.5177pp、bootstrap CI 与 p 舍入字段完全一致**证明统计口径未悄悄改变。合并结果只在统计兼容后写出，未把异常吞掉后拼接成伪完整结果。

### 主要数据与代码

- 主总体/分层/成本：`data/p3_lite0_score_first_ep2_val41745_merged.json`
- 完整逐条记录：`data/p3_lite0_score_first_ep2_val41745_merged.jsonl`
- 完整记录压缩版：`data/p3_lite0_score_first_ep2_val41745_records.zip`（本地另有 `.jsonl.zst`）
- 最终审计：`data/p3_lite0_score_first_ep2_val41745_merged_audit.json`
- 并行组 profile：`data/p3_lite0_fullval_parallel_profile.json`
- 分片恢复源代码：`probes/lite0_parallel_worker.py`
- 合并器：`probes/merge_lite0_val_workers.py`
- 全量独立审计：`probes/audit_p3_lite0_full_val.py`
- 父进度：`data/p3_lite0_fullval_parent_checkpoint.jsonl`

完整逐条 JSONL 为 **48,728,504 bytes（约 46.47 MiB）**。发布的 ZIP 为 **3,812,990 bytes（约 3.64 MiB）**，内含完整 `fullval_records.jsonl`；本地另有 zstandard 压缩版（3,864,960 bytes）。两种归档的**解压字节 SHA 与原文件完全一致**，不是挑选、截断或改变记录。SHA：`75f515531716d222125e01da3efdb0a36df80051f7c1ce63836137ca3ef6c06b`。

可用以下命令从标准 ZIP 直接重放完整审计：

```powershell
& 'D:\dsh vm工作区\.venv-ocr\Scripts\python.exe' -X utf8 probes/audit_p3_lite0_full_val.py `
  --result data/p3_lite0_score_first_ep2_val41745_merged.json `
  --profile data/p3_lite0_fullval_parallel_profile.json `
  --progress data/p3_lite0_score_first_ep2_val41745_records.zip
```

`.tmp/lite0_parallel_full_w0_profile.json` 到 `lite0_parallel_full_w3_profile.json` 还分别保留了四份完整 worker 执行证明。

## 7. 下一阶段：先处理退化组，再决定是否扩展 prefix

### 首选后续动作

1. **对 bond_changes=3 的 10 个新增/118 个丢失进行样本级诊断。** 先判断目标 Δ 本来是否已经在 completed 集合、为什么 Ranker 把它挤出 pool，以及它是精确 Δ 差异、多键组合相互作用、原子价态问题，还是 Kekulé 表示层的差异。不能把整个模块简单归因于“化学不合理”或“prefix 天生不够”。
2. 保持 gold 只用于事后诊断。**不能因为 gold 有三条键，就在推理时写 `if bond_changes==3: 用 mean`，那是借用金标规则。**
3. 若问题主要是 completed 中的选择器丢失，可在同一 completed 源和同一个 128 pool cap 下评估**固定、与标签无关的混合池/补源方案**，例如预先确定的 mean 候选与 Ranker 候选比例及去重规则。其结果必须实测：保留哪些旧命中、牺牲多少新命中、是否符合成本与下游排序要求。**比例不是预先保证有效，也不能用 test 调参。** 不能只把两个 128 池无条件取并集而不计预算。
4. 若失败真正来自早期 prefix 组合缺失，再针对该层优化 prefix 的**批量打分与兼容组合学习**。明确部分集合可能暂时电荷/价态未配平，不把每个 prefix 当成一个完整合法中间态去提前过滤。

### 现在不应当做什么

- 不因总覆盖已超过 67% 就宣称 Lite-0 在所有键编辑类型上都更好；
- 不将 bond_changes=3 的退化藏在总体平均值里；
- 不以扩大候选数量、gold 注入或改变 signature 定义来制造“高覆盖”；
- 不把当前小训练的 CoverageRanker 当成已经验证可用的 prefix 模型；
- 不直接开启更大的自回归生成器或 P4 路径搜索来替代本层诊断；
- 不将本轮单步覆盖率等同于完整机理成功率。**未来的 P4 路径搜索、终止与 P5 箭头仍应分别验收，尤其要保留首步、新键和多键组合的专门失败集合。**

## 8. 当前对 Lite-0 的定位

**可以支持它作为一个有证据的低成本候选选择路线，但还不应无条件替代 mean。** 它在全量 val 上有明确的总体 coverage 增益和很低的额外合法化次数，且首步/新键具有明显收益；可是多键组合退化证明，部署时需要组合级回退/混合对照和更强的失败分析，而不是一句“覆盖优先，所以只用新 Ranker”。
