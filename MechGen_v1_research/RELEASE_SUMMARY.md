# MechGen v1.0 正式研究版版本摘要（RELEASE SUMMARY）

- **发布标识**：`MechGen v1.0-research`（2026-12-22）
- **冻结主干**：`G2.6 ep2.0` + `F0_v2` + `adaptive_v3 / choice_v3`（完整体系、闭壳层、无映射自由模式）
- **主线版本衔接**：由 `Codex v39` 交接至 `Antigravity`（`v40` 交付，`v41 → v42` 按用户确认采信 Codex AI 评审 `336/384` 正式结项）

## 核心交付与状态一览

| 模块 | 目录 / 文件 | 状态 |
| --- | --- | --- |
| 正式研究主报告 | [reports/MechGen_v1.0_正式研究报告.md](file:///D:/机理生成/MechGen_v1_research/reports/MechGen_v1.0_正式研究报告.md) | 已完成 |
| 训练数据审计 | [data_audit/训练数据审计_羧酸酰胺化与肼类.md](file:///D:/机理生成/MechGen_v1_research/data_audit/训练数据审计_羧酸酰胺化与肼类.md) · [audit_results.json](file:///D:/机理生成/MechGen_v1_research/data_audit/audit_results.json) | 已完成（零 `torch`，精确匹配 `plan.json`） |
| 盲评统计与计分工具 | [review_stats/review_pipeline.py](file:///D:/机理生成/MechGen_v1_research/review_stats/review_pipeline.py) · [盲评状态与计分说明.md](file:///D:/机理生成/MechGen_v1_research/review_stats/盲评状态与计分说明.md) | **v1.0 已采信 Codex AI 评审（`336/384`）结项**；卡组与零 `torch` 计分工具保留备查 |
| 独立运行包与示例 | [runtime/](file:///D:/机理生成/MechGen_v1_research/runtime)（`mechgen-v1 1.0.0` + `g26_ep2.0.pt` + 6 个新开发例） | 已完成（3 例逐字对齐 + 隔离 venv E2E + 6 项防篡改全过） |
| 环境清单与依赖 | [ENVIRONMENT.md](file:///D:/机理生成/MechGen_v1_research/ENVIRONMENT.md) · [requirements.txt](file:///D:/机理生成/MechGen_v1_research/requirements.txt) | 已完成 |
| 交付封存清单 | `SHA256SUMS.txt` | 本次收尾生成并校验 |

## 关键哈希锚点

| 资产 | SHA-256 |
| --- | --- |
| `g26_ep2.0.pt`（运行包内置） | `45688d284e0632b8837db91785a44e349e64c51fc0f4e1c53f020dc203c593f6` |
| `final192_ep2_adaptive_v3_r1/SHA256SUMS.txt`（只读封存，776 项） | `67bc88880c9cc0a776ae4bd18671a3f3dbb0ce3d15442b3f4539cb653fc118c0` |
| `final192_ep2_adaptive_v3_r1` `freeze_sha256` | `53ae572c2ccc9aea31ff742a88024e83824bbda42e173bd16e8b909c8f068571` |
| `review_G26_final_Codex/blind/cards.html` | `ded3c0541168a947552a32ae88fd60324ddb35b943839a6c6aa7990404723826` |
| `review_G26_final_Codex/blind/评审口径.md` | `6f305e5675ed072e2b7015a2031a70e2a4c537a8ebe577af9cb812c9be3a3e51` |
| `review_G26_final_Codex/model_votes.json`（Codex AI 评审 · v1.0 采信） | `3f2672c1e7917ab46b002d22b0f67ec5e5e51bbff08ae3597f3bf510f2546a58` |

## 关键数值摘要

- **最终 192 题客观封存指标**：标准 `372/384 (96.88%)`、紧预算首达/推荐 `371/384 (96.61%)`、双中/单中/双失 `185/2/5`、重放 `540/540`、峰值内存 `923 MiB`、零超时、零跨不连通分量合步。
- **v1.0 最终采信评审结果（Codex AI 评审，不标为人工）**：推荐可接受 **`336/384 (87.50%)`**（95% CI `[82.81%, 91.93%]`；首达 `314/384 = 81.77%`，配对净增 `+5.73` 个百分点，95% CI `[2.86%, 9.11%]`）；外部人工盲评已按用户确认豁免（`WAIVED_BY_USER_FOR_V1`），工具与卡组保留备查。
- **训练集审计**：`11,871` 条去重羧酸酰胺化链中，非肼类胺 `10,826` 链游离酸直接进攻 `0%`（含缩合剂 `10,733/10,733` 活化）；肼类 `1,045` 链游离酸直接进攻 `98.66%`（含缩合剂 `609/623 = 97.75%` 保留缩合剂原样且未活化）。

## 保留边界与下一版事项（v1.0 已正式结项）

1. v1.0 采信的是 Codex AI 评审（按 `150` 组评审并回填，不标为人工）；匿名卡组与零 `torch` 计分工具保留供后续按需补充外部人工对照。
2. `228` 条源记录缺指纹、`lease 693` 远端 OS 访问日志未归档、`ep4_stop_best.pt` 上游排除史不可回证、`novel` 标签仅相对旧打分器 `1,502` 链。
3. 宿主全局 Python 未安装 `rdkit`（当前由 `D:\机理生成for deepseek\MechGen_793\vendor` 离线提供，独立部署需 `pip install rdkit==2026.9.3`）。
4. 新模型/扩训（含肼类 F3 清洗与轻微调）、路径评价器 A 与分轨仅主产物模式均留待下一版独立立项。
