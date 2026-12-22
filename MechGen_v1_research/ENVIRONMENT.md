# MechGen v1.0 运行环境清单

## 1. 基准验证环境（本机实测）

| 项目 | 版本 / 值 | 备注 |
| --- | --- | --- |
| 操作系统 | Windows x64 | 强制启用 Job Object 进程内存保护 |
| Python | `3.14.2`（`MSC v.1944 64 bit (AMD64)`） | 必须开启断言（禁止 `-O`） |
| PyTorch | `2.14.1+cpu` | `torch.use_deterministic_algorithms(True)` |
| NumPy | `2.4.0` | — |
| RDKit | `2026.09.3` | 宿主全局 `site-packages` 未安装，当前由 `D:\机理生成for deepseek\MechGen_793\vendor` 离线提供；独立部署环境请通过 `pip install rdkit==2026.9.3` 安装（隔离 E2E 验证已模拟独立 `site-packages` 安装） |
| `setuptools` | `84.2.0` | 独立运行包构建后端（`pyproject.toml`） |
| `pip` | `25.3` | — |
| CPU 线程上限 | `8` | 推理期硬限制 `1 <= threads <= 8` |
| 内存保护 | `2,048 MiB`（Windows Job Object） | 进程提交上限；最低预留空闲内存 `4 GiB`（启动时 `6 GiB`） |
| 重计算互斥 | `Local\MechGen793Heavy` | Windows 内核命名互斥锁，串行化重计算进程 |

## 2. 零 `torch` 模块范围

以下脚本与子命令严格禁止导入 `torch`（内置断言）：

- `MechGen_G26/final_eval/eval_final_v3.py verify`
- `MechGen_G26/final_eval/score_final_v3.py`
- `MechGen_v1_research/data_audit/audit_carboxylic_amidation.py`
- `MechGen_v1_research/review_stats/review_pipeline.py`（`compare` / `score`）
- `mechgen-v1` 的 `localize` / `verify` / `replay` / `inspect` 子命令

## 3. 目标部署安装命令

```bash
python -m pip install -r runtime/requirements.txt
python -m pip install --no-deps --no-build-isolation ./runtime
mechgen-v1 doctor
```

注：非 Windows 平台仍可运行推理与验证，但 `doctor` 会显式标注 Job Object 内存上限与命名互斥未强制生效（`enforced: false`）。
