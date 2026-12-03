# CoverageRanker 小训练 checkpoint（供下次训练初始化）

## 这是什么

`ckpt_ep2.pt` 是 **可训练的 CoverageRanker** checkpoint，不是“已解决覆盖率”的发布模型。

- 来自真实 train cache 的 8 个初始 optimizer step + 4 个 resume step。
- `epoch=2`；history 包含 ep0/ep1/ep2 完整记录。
- 新任务 `init_weights` 只继承模型权重，全新 optimizer/lr/epoch；真实 resume 已校验与 continuous 一致。
- `feature_scale` 从 1 开始训练；新增 14 维 prefix 特征的权重从 0 初始化并已有非零更新，不是双零鞍点版本。
- Encoder 被冻结用于本 smoke；`edit_proj/prefix_score/feature_scale` 是允许训练的参数。旧 `Ranker.score` 保持冻结，完整 Δ 与 prefix 由新 `prefix_score` 评估。
- 只用于 P3 下一中间态的候选覆盖学习，不用于直接生成完整机理。

## 附带文件

- `train_history.json`：三 epoch 的真实 loss、full/prefix loss、梯度、更新与 skipped 统计。
- `train_manifest.json`：数据/初始化/训练配置、vocab hash、冻结与可训练层。
- `smoke_results.json`：真实训练、保存/加载、resume 审计及学习参数实况。
- `checkpoint_sha256.txt`：checkpoint 的 SHA-256，便于校验复制完整性。

## 下次训练推荐方式

将它作为**权重初始化**，而不是把旧 optimizer/lr/epoch 当作长任务断点：

```powershell
& 'D:\dsh vm工作区\.venv-ocr\Scripts\python.exe' -X utf8 -m mechgen.p3.train_coverage `
  --init-weights data/p3_coverage_smoke/ckpt_ep2.pt `
  --cache data/p3_cache_full_ep28_b128p128 `
  --vocab-weights .tmp/vocab_weights.pkl `
  --out data/p3_coverage_train `
  --epochs 4 --batch-size 16 --max-records 20000 `
  --lr 1e-3 --lr-schedule cosine --device cpu `
  --shuffle-buffer 2048 --max-prefix-pairs 16
```

若要在同一个小实验上真实续训，使用 `--resume` 并遵循 checkpoint 中的原配置；不要把改变 batch size、lr、调度器的实验与 resume 混用。

## 训练/推理前必须知道

- 小训练仅证明可训练、保存/加载、resume 与真实梯度，**不代表 val/test coverage 提升或化学泛化**。
- 完整 Δ 的 score-before-apply 已跑通；prefix beam 也可用，但当前 prefix 逐项打分的成本很高，不能直接假设可承受全量生成。
- 下一轮必须先在独立 val 上做同 pool、同 prefix 预算/成本对照，再决定是否扩大训练。
- 未经新的租约与 CUDA 小规模验收，不声称该模型已做好大规模 GPU 训练。
