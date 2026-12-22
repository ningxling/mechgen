# MechGen v1.0 正式研究版交付目录

本目录为 MechGen v1.0 正式研究版的汇总交付包。所有历史实验目录、最终 192 题封存包（`MechGen_G26/final192_ep2_adaptive_v3_r1`）及盲评目录（`review_G26_final_Codex`）均保持只读未改动。

## 目录导航

- [`reports/MechGen_v1.0_正式研究报告.md`](reports/MechGen_v1.0_正式研究报告.md)：完整研究报告（范围、四维概念区分、192 题封存验收、盲评状态、数据审计、运行包验证、来源缺口与下一版建议）。
- [`data_audit/训练数据审计_羧酸酰胺化与肼类.md`](data_audit/训练数据审计_羧酸酰胺化与肼类.md)：零 `torch` 训练集审计报告、去重脚本 [`audit_carboxylic_amidation.py`](data_audit/audit_carboxylic_amidation.py)、结构化结果 [`audit_results.json`](data_audit/audit_results.json) 与明细 [`matched_amidation_blocks.jsonl`](data_audit/matched_amidation_blocks.jsonl)。
- [`review_stats/盲评状态与计分说明.md`](review_stats/盲评状态与计分说明.md)：v1.0 采信 Codex AI 评审（`336/384 = 87.50%`）结项声明，并保留匿名卡组与零 `torch` 计分工具 [`review_pipeline.py`](review_stats/review_pipeline.py)、自检 [`test_review_pipeline.py`](review_stats/test_review_pipeline.py) 与日志 [`pipeline_self_test.log`](review_stats/pipeline_self_test.log)。
- [`runtime/`](runtime/README.md)：完全解耦的 `mechgen-v1 1.0.0` 独立运行包（内置 `g26_ep2.0.pt` 权重、6 个全新开发例、隔离 venv E2E 测试及日志 [`verification.log`](runtime/tests/verification.log) / [`verification_report.json`](runtime/tests/verification_report.json)）。
- [`RELEASE_SUMMARY.md`](RELEASE_SUMMARY.md)：版本摘要、核心哈希锚点与未决问题清单。
- [`ENVIRONMENT.md`](ENVIRONMENT.md) · [`requirements.txt`](requirements.txt)：基准环境与依赖清单。
- `SHA256SUMS.txt`：本目录全量文件校验清单（排除自身）。

## 快速状态

- 最终 192 题客观到达：`372/384`（`96.88%`），紧预算 `371/384`（`96.61%`），重放 `540/540`。
- v1.0 评审结项：**采信 Codex AI 评审**（按 `150` 组评审回填，不标为人工）：推荐可接受 **`336/384`（`87.50%`）**，首达 `314/384`（`81.77%`），`adaptive_v3` 净增 `+5.73` 个百分点；不再等待外部人工盲评，卡组与工具保留备查。
- 独立运行包：与 `eval_final_v3.py` 逐字对齐，隔离目录安装/功能/6 项防篡改全过。
