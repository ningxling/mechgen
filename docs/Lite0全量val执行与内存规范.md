# Lite-0 全量 val：执行、内存与续跑规范

## 1. 已知风险与修复

曾尝试用旧 `_select_records` 对完整 val 一次性物化 selected records，用户随后报告进程 OOM。该全量预载命令已停止，**不再重复**，也不再通过提高内存上限来解决。

正式全量执行现在必须通过 `probes/run_p3_lite0_full_val.py`，由 `probes/lite0_stream_select.py` 返回**惰性记录迭代器**：

- 不在内存中建立 41,745 条原始 graph/dictionary 的完整列表；
- 只保留网格索引、少量已完成索引和当前正在处理的记录；
- 原始 `probe_p3_lite0_score_first.py`、epoch 2 模型与原始 `Ranker.forward` 保持不变；
- 当前进程每处理一段就检查实际工作集与历史峰值，保护线为 **8 GB**，低于用户要求的 10 GB；
- 内存无法测量或达到保护线时显式中止，不允许在“没有监控”的情况下宣称安全。

内存测量使用 Windows `GetProcessMemoryInfo`，已用极小人工阈值实际触发并验证保护逻辑。测量的是当前评测进程，不是虚构的全局资源上限。

## 2. 阶段 A 实测结果

| 验证 | 数据/规模 | 时间(s) | 峰值工作集(MB) | 结果 |
|---|---|---:|---:|---|
| 全量流式选择 | 41,745 步 | 20.09 | **238.28** | 全步覆盖，无重复/漏步；不预载全部图 |
| 旧选择器 vs 流式选择器 | 64 个分布样本 | 40.38 | **285.73** | 64/64 模型输入、Graph signature、网格 metadata 一致 |
| 真实 Lite-0 生成预运行 | 256 个分布样本 | 92.42 | **374.14** | native 8/8、apply-first 16/16、replay 256/256、原 Ranker 分数差 0 |
| 断点后续跑 | 从 128 行进度到 256 行 | 64.47 | **301.74** | 256 个不同 cache index，覆盖/分层/计数与成本一致 |

续跑检查排除了实际计时差异；不把 wall-time 数值误当成必须逐位一致的化学或模型结果。评测任务恢复的是**尚未生成的记录**，不是在重新训练模型。

### 预运行覆盖不作总体结论

256 步预运行的 mean/Ranker 命中为 161/167，配对 Δ=+2.3438pp，新增 12、丢失 6；配对 CI 含 0。它用于接口、内存与续跑验收，**不能代替完整 val，也不能选择性使用它替换先前不同网格的 819 步结果**。

## 3. 全量执行约定

将使用正式流式调度器：

```powershell
& 'D:\dsh vm工作区\.venv-ocr\Scripts\python.exe' -X utf8 `
  probes/run_p3_lite0_full_val.py `
  --profile-out data/p3_lite0_fullval_profile.json `
  --limit 41745 --stride 1 `
  --out data/p3_lite0_score_first_ep2_val41745.json
```

- 固定 epoch 2 best checkpoint、原始 Ranker.forward、同一 completed-Δ 源；
- pool=128、beam=128、top_edits=96、max_actions=8；
- `stride=1` 强制完整 41,745 个不同 cache index，不是重复同一条网格；
- 最终池仍逐一 `apply_checked`，按 `next_state.signature()` 去重；
- 不注入 gold，不加载 CoverageRanker 小训练权重做混淆对照，不改 prefix；
- 逐条 JSONL 保存进度，已有 checkpoint 可用 `--resume` 接续，配置不一致时拒绝混合。

## 4. 资源预算

- 模型约 9.07 MiB；val 缓存 22 文件、266.8 MiB，均已在本地；
- Python/Torch/RDKit/zstandard 已实跑，无新软件或数据集下载；
- 全量逐条结果预计约 44.5 MiB；内存快照与小型报告另占少量空间，D 盘空间充足；
- 单 CPU 线程，固定代码/权重/网格，8 GB 进程内存保护线；
- 256 步实测约 92 秒，包含模型/缓存读取、真实生成、对照与 replay 审计；全量按**约 3–5 小时**估算，以后以真实进度更新，不把小时数写成保证。

**不新增 GPU 租约，也不增加 GPU 费用。**

## 5. 全量审计与后续决策

`probes/audit_p3_lite0_full_val.py` 将检查：

1. 41745 个不同、连续的 cache index，metadata/网格/代码/权重哈希；
2. 每步 `scored_completed == completed_unique`，pool≤128，apply_checked 与完整合法化成本；
3. native 与 apply-first 控制、replay、原始 Ranker 分数一致；
4. 无 gold 注入，完整覆盖、新增/丢失、精确 McNemar 与 bootstrap；
5. 首步、新键、多键/键变化数分布；
6. 全流程实际峰值内存、时间分位数与完整 profile。

后续只根据真实失败层进一步处理：

- completed 中有而 pool 中没有 → 优化完整 Δ 选择；
- raw edit/top-96 中已不存在或 prefix 被剪 → 优化批量 prefix 打分或小规模 coverage 学习；
- 编辑语法/新键来源不足 → 再讨论化学动作空间，而不是以大模型或扩枚举掩盖。

不因全量速度慢而降低样本、放松化学合法性、注入 gold 或悄悄改写样本。模型与尚未完成训练的新 CoverageRanker 也严格分开报告。
