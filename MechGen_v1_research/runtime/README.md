# MechGen v1.0 独立运行包（`mechgen-v1`）

本目录为 MechGen v1.0 正式研究版的**自包含独立运行包**，冻结架构为 **完整体系、闭壳层、无映射自由模式**：`G2.6 ep2.0` + `F0_v2` + `adaptive_v3 / choice_v3`（`max` 对称池化、单氢往返拦截、`tie_first`）。本包不依赖外部项目目录、训练缓存、留出题、私钥或历史阶段代码。

## 1. 适用边界

- 支持：闭壳层（无自由基）、无立体化学、原子总数 `1..192` 的完整质量/氢原子/总电荷守恒体系，初末态使用互不重叠的 `m{id}` 原子编号（默认 `m1..mN` 与 `m1001..m1000+N`）。
- 不支持：开壳层/自由基、显式手性/顺反立体化学、仅主产物模式（留待下一版）。
- 重要声明：终态匹配证明的是“在给定完整原子/电荷守恒图之间存在可重放、合法的基元步骤序列”，不等价于实验主导机理或化学可接受性终裁。

## 2. 环境与安装

兼容环境：Python `>=3.10`（支持 CPU 或 CUDA 版 PyTorch）。  
精确复现基准环境（Windows CPU 验收记录）：Python `3.14.2`、`numpy==2.4.0`、`torch==2.14.1+cpu`、`rdkit==2026.9.3`（详见 `../ENVIRONMENT.md` 与 `../requirements.txt`）。

```bash
# 方式 A：可编辑安装（推荐用于开发与提交 PR）
python -m pip install -e .
mechgen-v1 doctor

# 方式 B：离线/无隔离构建安装
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation .
mechgen-v1 doctor
```

默认权重位于 `weights/g26_ep2.0.pt`（SHA-256: `45688d284e0632b8837db91785a44e349e64c51fc0f4e1c53f020dc203c593f6`），校验信息见 `weights/WEIGHTS_SHA256.json`。

### 安全与资源保护

- 推理默认 CPU 线程上限 `8`、`torch.use_deterministic_algorithms(True)`、`torch.inference_mode()`。
- Windows x64 自动启用 `2,048 MiB` Job Object 进程内存上限与 `Local\MechGen793Heavy` 互斥锁（防止并发重计算）；非 Windows 平台会在 `doctor` 中显式报告 `enforced: false`。
- `verify`、`replay`、`inspect`、`localize` 子命令严格零 `torch` 导入。

## 3. 输入格式与默认预算

输入 JSON 严格仅含两个顶层键：

```json
{
  "initial": {
    "atoms": [["m1", "C", 0, 0, 0, 1, 0, 0], ...],
    "bonds": [["m1", "m2", 1], ...],
    "stereo": []
  },
  "goal": {
    "atoms": [["m1001", "C", 0, 0, 0, 1001, 0, 0], ...],
    "bonds": [["m1001", "m1002", 1], ...],
    "stereo": []
  }
}
```

每个原子元组为 `[key, elem, charge, radicals, n_h, map_id, isotope, chiral]`。初态与末态的原子编号空间必须互斥。

默认冻结预算：

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--max-depth` | `10` | 最大机理步数 |
| `--max-expansions` | `10` | 最大展开批次数（16 抽/批） |
| `--batches-per-node` | `2` | 单节点最多批次数 |
| `--seconds` | `90.0` | 单次运行墙钟上限 |
| `--capacity` | `128` | 单节点候选池上限 |
| `--extra-cap` | `2` | 首达后 `adaptive_v3` 额外批上限 |
| `--threads` | `8` | CPU 线程数（硬上限 `8`） |

## 4. 常用命令

```bash
# 1) 环境与权重自检
python -m mechgen_v1 doctor

# 2) 从 SMILES 生成编号隔离输入
python -m mechgen_v1 localize \
  --start-smiles "Oc1ccccc1.ClCc1ccccc1.[O-]C(=O)[O-]" \
  --goal-smiles  "O(Cc1ccccc1)c1ccccc1.[Cl-].OC(=O)[O-]" \
  --out case.json

# 3) 对共享编号 JSON 进行本地化重编号
python -m mechgen_v1 localize --input-json shared.json --out localized.json

# 4) 执行搜索（同时写出 result.json.gz 与 result.json.gz.sha256 旁证）
python -m mechgen_v1 search --input case.json --seed 71230001 --out result.json.gz

# 5) 零 torch 完整防篡改与重放校验
python -m mechgen_v1 verify result.json.gz --input case.json

# 6) 零 torch 独立路径证书重放
python -m mechgen_v1 replay result.json.gz

# 7) 零 torch 化学检查（中间体、成断键、电子归属、共振、原子来源与歧义、推荐与备选）
python -m mechgen_v1 inspect result.json.gz --out inspect.json
```

## 5. 新开发示例与端到端验证

`examples/` 下包含 6 个全新独立开发例（不含任何留出题）：

- `ex01_phenol_sn2.json`：酚 + 苄氯 + 碳酸根（标准成功到达）
- `ex02_reductive_amination.json`：还原胺化（验证多步与备选路径）
  - 跨平台提示：候选枚举路径数与索引可能随操作系统/PyTorch 版本略有差异（如 Windows `torch 2.14.1+cpu` 基线为 `7` 条路径、`recommended_idx=3`；Linux `torch 2.16.0+cpu` 实测为 `8` 条路径、`recommended_idx=4`），推荐路径的化学内容一致（`[2,2,2,2,2,3]`）；`tests/verification_report.json` 记录的是上述 Windows 基线。
- `ex03_resonance_kekule.json`：目标苯环翻转 Kekulé 共振式（验证 `resonance` 证明与 `witness`）
- `ex04_boc_deprotection.json`：酸性脱 Boc（验证 6 步成功与 `--max-expansions 2` 预算耗尽）
- `ex05_incompatible_inventory.json`：原子不守恒非法输入（验证明确拒绝）
- `ex06_shared_ids.json`：初末态共享编号（验证直接运行被拒、`localize` 修复后可通过）

运行独立隔离验证（注意：脚本使用 `python -m venv --system-site-packages`，请从自身/系统 `site-packages` 已安装 `torch` 与 `numpy` 的解释器启动，勿在缺少系统 `torch` 的嵌套 venv 中运行）：

```bash
python tests/test_standalone_e2e.py --rdkit-dir <path-to-rdkit-site-packages>
```
