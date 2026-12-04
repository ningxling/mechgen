# 数据、模型与证据导航

## 目录里有什么

这里混合保存两类资产：

1. **可随仓库保留的小规模、可辨识的模型、结果和证据包**；
2. **对更大训练/生成缓存的来源说明和可再生要求**，不等同于这些缓存本身都已经入库。

请先参考 [文档导航](../docs/README.md) 与 [现阶段问题与证据](../docs/PROJECT_STATUS.md)。**大型 FlowER/P2/P3 训练缓存、逐条原始 JSONL、生成的临时文件仍应通过 source/checkpoint/分片重建或私有提供给评审者，而不能只按目录名理解为已经公开交付。**

## 模型与固定缓存结果

| 文件/目录 | 内容与该怎么理解 |
|---|---|
| `p3_full128_results/best_checkpoint.pt` | epoch2 模型权重；SHA-256 `9cfac4d8ca9f91b48ce91d6956234d51b9b36a96611e58fc60a93bf76effb354`。 |
| `p3_full128_results/best_checkpoint.json` | checkpoint 选择信息与 model hash 记录。 |
| `p3_full128_results/ckpt_ep0.pt`、`ckpt_ep1.pt`、`ckpt_ep2.pt` | 训练轮次的原始 checkpoint。 |
| `p3_full128_results/eval_val_best.json` / `eval_test_best.json` | 固定 clean-pool 的全量 val/test 结果及分层统计。 |
| `p3_full128_results/train_history.json` / `train_manifest.json` / `result_audit.json` | 训练/选择/证明资料。 |
| [`P3_full128最终报告`](../docs/P3_full128最终报告.md) | 这些结果的意义、缓存口径及生成瓶颈。 |

固定 clean-cache 的 test proposal recall 是 **44.92%**。它与随后线上 raw-mean prefix 和新的 completed-Δ 源最终测得的 **62.08% / 67.26%**（不同选择器、同源 val）不是同一协议递增曲线，不能直接写成模型从 45% 提升到 67%。

## 全量 val 的记录

### 证据包

[`p3_lite0_score_first_ep2_val41745_records.zip`](p3_lite0_score_first_ep2_val41745_records.zip)

- 包含完成 41,745 步 Lite-0 全量 val 的逐条验证记录；
- 原始记录约 **48,728,504 bytes**，压缩包约 **3.81 MB**；
- 解包内容 `fullval_records.jsonl` 的 SHA-256 应为：

```text
75f515531716d222125e01da3efdb0a36df80051f7c1ce63836137ca3ef6c06b
```

解压校验实例见 **[REPRODUCIBILITY](../docs/REPRODUCIBILITY.md#4-恢复用于复现的全量val逐条记录)**。

### 结果凭证

对应报告：

- [全量 val 分片验证报告](../docs/Lite0全量val分片验证报告.md)
- [全量 val 执行与内存规范](../docs/Lite0全量val执行与内存规范.md)

这些验证不等于原始训练 cache 的所有依赖都已在仓库中随附。还有 vocab、输入缓存、生成源及工具链版本需要与 manifest 对应。

## 118 个三键退化与尾池实验

### 推荐的精简证据包

[`p3_bond3_tail_evidence.zip`](p3_bond3_tail_evidence.zip)（约 104 KB）

包含 12 个经内容 hash 和 ZIP CRC 校验的文件，其中有：

- mean/ranker 丢失的 118 个退化样本逐条追踪；
- `tail96` 尚未追回的 7 个案例和同批 254 个对照的 `tail101` 复测；
- head/tail 选择曲线、同 source candidates 的运行配置、离散保护边界；
- 尾池实现与 CB 接口的单案例实际测试；
- 相关代码、报告和 SHA 清单。

配套可直接查看：

- [配对审计 JSON](p3_bond3_tail_audit.json)
- [真实 CB 集成测试 JSON](p3_tail_pool_integration_test.json)
- [来源清单与 hash](p3_bond3_tail_manifest.json)

`tail_quota=101` 是**仍需全量 val 配对验证的可选规则**。数据文件显示的是特定退化组+254 个对照的可追溯结果，不是任何反应类型、完整机理或稳定的全局提升保证。

其中 manifest/证据 ZIP 保留的是**打包时的快照**；而[`p3_tail_pool_integration_test.json`](p3_tail_pool_integration_test.json)是可重跑的实际接口测试。重复运行具有同一化学和签名验收条件下，仍可能有不同的 OS/Python内存占用档与进程峰值。这类环境 profile 不应伪装成化学指标，也不要把不同时间的单独报告/缓存指纹混写为同一次运行。

## 入口实测记录

[reproducibility_entrypoint_checks.json](reproducibility_entrypoint_checks.json) 记录了本轮从仓库目录以外运行三个基础 selftest 与真实尾池接口的结果、环境和适用范围。它验证的是入口/路径可移植性和所跑案例的检查，不取代原有全量验收或完整机理正确性判断。

## 什么没有自动进入仓库

- 全量 FlowER 原始和训练后派生大缓存；
- prefix、full completed Δ 的所有大型离线生成集；
- 大型工作目录、进程 profile、失败/重试缓存和临时图像等；
- 原始 JSONL（若相应证据 ZIP 已完整保存并验证，则优先提供已校验 archive）；
- 仅用于本机开发的 credentials、路径私有配置和未审批的模型/数据集下载副本。

目录中的部分本地未跟踪数据不能视作“已经提交并经核验的公开证据”。以后若纳入新附件，应至少记录：

```text
来源/split、cache-index 原则、数据 schema、必要的 vocab/checkpoint、
生成/去重参数、实际样本数、文件 hash、可否公开再分发
```

## 如何选择资料而不是截图

如果你要：

| 目的 | 先取什么 |
|---|---|
| 判断总体当前方法如何 | `docs/PROJECT_STATUS.md`，然后按阶段阅读正式报告 |
| 复现固定缓存模型结果 | `p3_full128_results/` 的 best/model hash、eval JSON、原始报告及相应缓存证明 |
| 复现全量 Lite-0 配对 | 全量 records ZIP、报告、candidacy 规则、score/apply profile 和 probe 集群规则 |
| 查看三键退化是否真的好起来 | 尾池证据包中逐条状态、目标 signature、真实 apply 记录和同一对照 |
| 生成自己的困难候选或讨论表示 | 先读 full-Δ 设计文档；该设计**尚未实现联合模型** |

## 许可与再分发限制

项目为私人研究仓库。此导航只整理资产和复现实验的边界，**不构成将训练数据、第三方参考实现或其他外部数据集公开再分发的授权**。对应来源、许可和访问条件应保持独立可查；未自动更改 GitHub 的公开可见性或开源协议。
