# 贡献与 Pull Request 指南

欢迎导师与合作者参与评审和提交 Pull Request（PR）。本仓库已转为**公开仓库**以支持 Fork 与 PR 协作流程。

## 1. 提 PR 流程

1. 点击仓库右上角 **Fork**，将 `ningxling/mechgen` 派生到自己的 GitHub 账号下。
2. 在自己的 Fork 中从 `main` 新建功能/修订分支（例如 `review/doc-clarification` 或 `fix/localize-edge-case`）。
3. 提交修改并推送到自己的分支，然后向 `ningxling/mechgen` 的 `main` 分支发起 Pull Request。
4. `main` 分支已启用保护：所有合并均须通过 PR 审核（不支持直接推送或强制推送 `main`）。

## 2. 目录边界与冻结区说明

请在修改前区分以下两类区域：

| 区域 | 属性 | 说明 |
| --- | --- | --- |
| `MechGen_v1_research/runtime/mechgen_v1/` | 可开发/可提 PR | v1.0 独立运行包源码与工具（`doctor`、`localize`、`search`、`verify`、`replay`、`inspect`） |
| `mechgen/`、`probes/`、`docs/`、`tools/` | 可开发/可提 PR | 历史 P0–P3 核心代码、探针、设计/评审文档与辅助工具 |
| `MechGen_v1_research/` 交付证据与 `SHA256SUMS.txt` | **冻结快照（慎改）** | 含 `reports/`、`data_audit/`、`review_stats/`、权重 `g26_ep2.0.pt` 与校验清单；若确需修订文档或运行包，请在 PR 描述中说明影响，避免无意破坏哈希一致性 |
| `data/` | **历史证据快照** | P0–P3 小型验证结果与证据包，除非明确修订证据文档，否则请勿改动 |

> **说明**：最终 192 题封存验收的原始盲测输入、答案键（`key.json`）及私有元数据均保存在本地离线目录，**不随本公开仓库分发**。

## 3. 快速安装与本地自检

### 运行 `MechGen v1.0` 独立运行包

支持 Python `>=3.10`（CPU 或 CUDA 版 PyTorch；精确 Windows CPU 验收基线见 `MechGen_v1_research/ENVIRONMENT.md`）：

```bash
cd MechGen_v1_research/runtime
python -m pip install -e .
mechgen-v1 doctor
```

可用示例位于 `MechGen_v1_research/runtime/examples/`（6 个独立开发例，含 `ex01`–`ex06`）。

### 历史 P0–P3 核心自检

在仓库根目录执行（需已安装 `mechgen` 依赖环境）：

```bash
python -X utf8 mechgen/selftest.py
python -X utf8 mechgen/selftest_p1.py
python -X utf8 mechgen/selftest_apply.py
```

### 提交 PR 前的自查建议

- 修改 `MechGen_v1_research/runtime/` 时，确保不引入本地盘符路径、历史工作区路径或非公开数据引用。
- 若修改了 `MechGen_v1_research/` 下受 `SHA256SUMS.txt` 校验的文件，请在 PR 中注明是否需要维护者重新生成校验清单。
- 不要在代码、日志或配置中提交本机个人目录路径、密钥或大体积临时缓存。

## 4. 开源协议与数据使用声明

本仓库**暂未附加开源协议（no open-source license）**。当前公开仅用于学术评审、导师指导与 Pull Request 协作；不构成对代码、模型权重或仓库内第三方衍生数据/参考实现（如 PMechDB、FlowER、ArrowFinder 参考代码等）的开源再分发授权。
