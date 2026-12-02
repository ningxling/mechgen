# P3/P4 GPU 训练路线（2026-12-02 定）

## 0. 决策摘要（用户确认）

- **显卡**：天数智芯 **BI-V150S**（¥0.50/GPU·h，32GB，Iluvatar CoreX CUDA 兼容）。先租 1h 验 PyTorch 兼容，通过长租；不通过回退 **A100 80GB**（¥4.86/h，零摩擦保底）。**昆仑芯 P800 跳过**（XPU 非 CUDA，移植摩擦大）。
- **规模**：**128→256→512 逐步提升，每个从头训**。小模型价值是「便宜定超参 + 验管线」，**不是**用权重初始化大模型（warm-start 扩宽对我们弱基线不划算）。超参（lr/batch/epoch/早停）从 128 迁到 256/512。
- **训练离线**：预计算与训练时间解耦。缓存落节点磁盘，训练读节点本地缓存**自主离线跑**，本机可关机。联通仅用于一次性上传/启动/取结果。
- **预计算位置**：全量在**节点现算**（B-lite GPU beam），只传源码+源数据一次，不传巨大缓存。
- **预算宽松**：便宜卡 → 全程 ~12–30h 仅 ¥6–15，可放开做规模对照/调参/重试。

## 1. 模型规模（隐藏维已参数化，成比例）

| 配置 | 参数量 | proposer d_h | ranker d_score | 用途 |
|---|---|---|---|---|
| 48/2 | 0.15M | 128 | 256 | 本地小闭环基线（已验，val 召回 13%） |
| **128/4** | **0.78M** | 128 | 256 | GPU 起步基线 |
| 256/6 | 3.83M | 256 | 512 | 对照 |
| 512/8 | 18.27M | 512 | 1024 | 对照上限 |

d_model 须被 heads 整除。模型极小，32GB 显存绰绰有余；**真瓶颈是 CPU 候选生成，非 GPU**。

## 2. 流水线（4 阶段）

```
租卡 → 环境验证(gpu_smoke) → ① 节点预计算(B-lite) → ② P3批训练 → ③ 评估+规模对照 → ④ P4搜索
```

### ① 候选预计算（节点，B-lite GPU beam）
```
python -m mechgen.p3.precompute --ckpt <参考模型> --beam gpu --device cuda \
    --split train --workers <节点CPU核数> --out data/p3_cache_train
# val 缓存（训练监控用，小）
python -m mechgen.p3.precompute --ckpt <参考> --beam gpu --device cuda \
    --split val --sample-chains 3000 --out data/p3_cache_val
```
- GPU beam 把组合压到 ms；apply_checked 留 CPU（~13ms/步，化学硬约束精确）。
- 140 万步：8 核 ~1h / 16 核 ~30min。**沙箱注意**：multiprocessing 需命名管道，节点 unrestricted 无此问题（本地沙箱曾 WinError5）。

### ② P3 批训练（GPU）
```
python -m mechgen.p3.train_batched --cache data/p3_cache_train --out data/p3_gpu_128 \
    --d-model 128 --n-layers 4 --batch-size 64 --epochs 30 --lr 1e-3 \
    --lr-schedule cosine --device cuda --val-cache data/p3_cache_val --val-every 1
```
- 批安全提议器（一次批前向 + 切片），ranker 向量化，纯 torch 无 RDKit。
- cosine lr 调度 + 梯度裁剪 clip5（治召回抖动）+ 每 epoch val 监控 + 检查点含 opt 状态可续训（`--resume`）。
- 估算：batch64 全批处理 ~7–15min/epoch，30 epoch ≈ 4–8h。
- 续训：`--resume data/p3_gpu_128/ckpt_epN.pt --epochs 40`。

### ③ 评估 + 规模对照
```
python -m mechgen.p3.evaluate --ckpt data/p3_gpu_128/ckpt_ep29.pt --split test --limit-chains 200
```
- 三指标分离：proposal_recall@K（clean）/ oracle_rank@K（注入诊断）/ end_to_end_hit@k（clean 排序）+ gold_truncation_rate。
- 128/256/512 各从头训，比 val/test 召回 + 算力，选最优规模。

### ④ P4 搜索（P3 落地后）
- 搜索引擎（beam/best-first over states）+ H1 图距离 vs H2 学习剩余步数（H2 是另一 GPU 训练任务）。
- 接入训好的 P3 当打分器；terminal_match + benchmark（oMe-Gold 196/858）。

## 3. 租卡前工程清单（已完成 ✅）

- ✅ **提议器批安全化**：pair 头逐样本选中心 + round(1e-5) 稳定 topk；slice_prop_out 切片；审计候选池 Jaccard>0.9。
- ✅ **train_batched 增强**：lr 调度（cosine/step）+ val 快速监控 + 检查点续训 + 梯度裁剪。
- ✅ **隐藏维参数化**：d_h/d_score/d_field 随 d_model 成比例，小模型向后兼容。
- ✅ **B-lite GPU beam**：beam_gpu.py，Jaccard 0.9915 等价，CPU 即 2.2×。
- ✅ **候选预计算管线**：precompute.py，链级随机抽样，pickle+zstd 分片，multiprocessing。
- ✅ **ranker 向量化**：一次 MLP 批打分。

## 4. 环境验证与上传（租卡后第一步）

### 兼容 smoke（BI-V150S 必做）
```
python probes/gpu_smoke.py --device cuda   # 验 encoder 前向反向 + B-lite beam + 批训练一步
```
- Iluvatar：装 CoreX torch（厂商提供）；A100：`pip install torch --index-url https://download.pytorch.org/whl/cu121`。
- smoke 通过才长租；失败回退 A100。

### 代码/数据上传
- 代码：`git clone https://github.com/ningxling/mechgen`（私有，用 PAT）。
- 源数据 `data/flower_minimized_v1`（291k 链，大）：scp/rsync 一次性传节点，或节点从对象存储拉。
- 参考模型 ckpt（预计算用）：传 `data/p3_small_fixed/ckpt_ep7.pt`（小，4.9MB）或节点先训一个。
- 训练自主离线跑；本机仅启动 + 取回 ckpt/history/eval。

## 5. 成本估算

| 阶段 | 耗时 | BI-V150S | A100 |
|---|---|---|---|
| 环境验证 | 0.5–1h | ¥0.5 | ¥4.9 |
| 预计算 | 0.5–1h | ¥0.5 | ¥4.9 |
| P3 训练（128） | 4–8h | ¥2–4 | ¥20–39 |
| 256/512 对照 | 6–12h | ¥3–6 | ¥29–58 |
| 评估 | 1–2h | ¥1 | ¥5–10 |
| **合计** | **~12–24h** | **~¥6–12** | **~¥60–120** |

## 6. 风险

- **Iluvatar 兼容**：CoreX torch 与标准 CUDA torch 行为可能有差；smoke 必验，失败回退 A100。
- **节点 CPU 核数**：预计算 apply_checked 吃 CPU，租前确认 ≥8 核。
- **topk 数值敏感**：批 matmul FP 噪声已用 round(1e-5) 治理；训练自洽。
- **训练波动**：cosine lr + clip5 已加；按 val recall 早停。