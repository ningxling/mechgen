# 复现说明：环境、依赖、证据与边界

## 1. 这里说的“复现”分几层

本仓库并不要求每位评审者立即重训整个模型。建议先分清：

1. **读证据**：审查已经保留的逐条 pool/signature、rank、apply 与 cost 记录；
2. **运行已有探针**：在完全相同的 checkpoint、vocab、输入缓存与代码 hash 下检查生成与选择；
3. **重跑全量报告**：需要完整 val/test cache，以及整个预处理和 worker 执行协议；
4. **开发新评分器或生成器**：另行遵守训练 split、source provenance 和 holdout 冻结，不把当前证据包误当成训练集。

**上传文档/checkpoint/结果证据 ≠ 所有原始大缓存、训练依赖和运行环境均已一体化交付。** 这是当前人工研究仓库尚待加强的可复现边界，不包装成已经有一键构建方案。

## 2. 本机已经实际使用的研究环境

本次相关的真实 P3 原型、三键追踪与 CB 尾池测试使用的是下列环境：

| 组件 | 实测版本 |
|---|---|
| Python | **3.10.11** |
| 操作系统 | **Windows 10（x64）** |
| PyTorch | **2.14.1+cpu** |
| CUDA build / CUDA available | **None / False** |
| RDKit | **2026.09.2** |
| NumPy | **2.2.6** |
| zstandard | **0.25.0** |

原研发环境目录为 `D:\dsh vm工作区\.venv-ocr\Scripts\python.exe`。该目录仅用于说明实证时的一致性，**不是其他用户的环境安装要求，也不意味着 Linux/CUDA 上已保证同样结果**。

### 新建环境时应注意

- 代码核心依赖主要是 PyTorch、NumPy、RDKit，部分 P2/cache 代码还需要 zstandard；
- 根目录当前**没有经过验证的一键安装包或跨平台 lockfile**；不能把它当作安装即复现的 PyPI 产品；
- `torch==2.14.1+cpu` 是实测的 CPU 构建信息。新环境的 CPU wheel/index 应与所用平台及代码核验匹配，而不是未经检查就改成另一种构建；
- RDKit 版本可能改变规范化/芳香性处理。这里用于评价的 **graph signature** 也必须遵循项目自己的完整状态字段，不涉及把不同 Kekulé 状态强行合并成同一个 canonical SMILES；
- 一些数据处理、纯 JSON 审计脚本可以用普通 Python 3.14，但化学图/PyTorch 推理应使用上述已验证的依赖环境，不要混用一个只有通用分析库的 interpreter；
- 旧文档可能有零散的本机路径。以 `Path(__file__)` 的仓库根组织约定为准，但 **原始缓存、vocab、data/checkpoints 的位置仍须满足各 probe 自己的参数或 manifest**。

基础自检入口（先把依赖装好）：

```bash
python -X utf8 mechgen/selftest.py
python -X utf8 mechgen/selftest_p1.py
python -X utf8 mechgen/selftest_apply.py
```

这些是历史 P0/P1 验收入口，并不因为当前 README 可执行就暗示历史测试数自动适用于所有新修改。最新 P3 增量的单独接口测试是：

```bash
python -X utf8 probes/test_tail_pool.py
```

该命令**不只执行 mock 单元测试，还会实际为一个 val 样本做 P3 生成**，需要真实模型/cache/相关本地资产；不是一个纯离线下载式 mock 演示。

### 本次文档复核时实际运行的入口

为了给出可复核的对外入口，本次不仅改写 README，还做了最小入口调整：三处旧 selftest 的根路径从写死本机目录改为 `Path(__file__).resolve().parents[1]`，然后从**项目目录之外**逐个实际执行脚本。

| 入口 | 实际结果 |
|---|---|
| `mechgen/selftest.py` | **26 PASS / 0 FAIL**，exit=0（轻量自检，未 rerun full PMechDB） |
| `mechgen/selftest_p1.py` | **33 PASS / 0 FAIL**，exit=0 |
| `mechgen/selftest_apply.py` | **39 PASS / 0 FAIL**，exit=0 |
| `probes/test_tail_pool.py` | 真实 `cache_index=784` 的端点、signature、CB 与成本/内存检查通过，exit=0 |

对应结构化记录：[入口实测 JSON](../data/reproducibility_entrypoint_checks.json)。

通过的是这些代码入口/接口检查，不是全量 P2 数据集回归，也不是通用化学机理的全路径验收。尾池单例在这次执行中用了 128 个候选、1289 个完整 Δ 打分、151 个实际合法化和 10 个缓存命中；这个数目不能外推为每步固定成本。

## 3. 需要配齐的资产与来源

| 资产 | 性质/用法 |
|---|---|
| `data/p3_full128_results/best_checkpoint.pt` | epoch2 的评价/初始化权重，SHA-256 为 `9cfac4d8ca9f91b48ce91d6956234d51b9b36a96611e58fc60a93bf76effb354`。不是新的联合 head 模型。 |
| `data/p3_full128_results/train_manifest.json` | 模型和固定缓存训练/选择的来源地图。 |
| `data/p3_full128_results/eval_val_best.json`、`eval_test_best.json` | 固定缓存全量 val/test 的记录；不要与随后在线 newly-completed 源直接混比。 |
| `data/p3_cache_val_ep28_b128p128` | 当前 raw-mean completed 全量 val 的输入 cache。需满足 `split=val` 与相应结构/source hash。 |
| `.tmp/vocab_weights.pkl` | 本研究实践中使用的 vocab 资产；当前实验记录的 vocab hash 为 `3c24f31d08f31a7f`。`.tmp` 是工作资产路径，并不等同于已随 Git 发布的一份完全自足的数据包。 |
| `data/p3_lite0_score_first_ep2_val41745_records.zip` | 已核验的 41,745 步逐条结果 archive；不是固定原始输入 cache 本身。 |
| `data/p3_bond3_tail_evidence.zip` | 118 例、其余 7 例、254 对照及实现/测试的精简证据包。 |
| P2 的 split/minimized/training view 资产 | 用于真正的训练/数据重建；必须遵守反应指纹及对应 source/checkpoint，而不是随机 step 重新划分来宣布泛化。 |

在运行已有脚本前，需要检查其默认路径（例如 `--cache`、`--vocab`、`--history`）是否对应你手上恢复的资产。**如果必要资产缺失，不应通过伪造较小 demo 或换一组验证记录来宣称整个实验已复现。**

## 4. 恢复用于复现的全量 val 逐条记录

下面的标准库代码会从已验证的 archive 读出 `fullval_records.jsonl`，校验内容 hash 和字节数，并按已有 probes 所期待的 merged JSONL 名称写入。它是恢复逐条结果证据，不是生成新的评估结果。

```python
from pathlib import Path
from zipfile import ZipFile
import hashlib

root = Path.cwd()
archive = root / "data/p3_lite0_score_first_ep2_val41745_records.zip"
out = root / "data/p3_lite0_score_first_ep2_val41745_merged.jsonl"

with ZipFile(archive) as z:
    payload = z.read("fullval_records.jsonl")

assert len(payload) == 48728504
assert hashlib.sha256(payload).hexdigest() == (
    "75f515531716d222125e01da3efdb0a36df80051f7c1ce63836137ca3ef6c06b"
)

if out.exists():
    raise FileExistsError(f"拒绝覆盖既有逐条结果：{out}")
with out.open("xb") as f:
    f.write(payload)
```

如需避免当前目录已有另一份评估记录，请先改名/复制到单独工作目录，并相应传入 `--history`，而不是覆盖它。

## 5. 三键退化诊断与尾池入口

先读：

- [问题与根因报告](P3三键退化诊断与尾池保护方案.md)
- [配对审计 JSON](../data/p3_bond3_tail_audit.json)
- [数据和证据导航](../data/README.md)

可以复核现有记录及 hash：

```bash
python -X utf8 probes/audit_bond3_tail.py
```

需要真正重新从 cache 生成时，现有探针的入口可参考：

```bash
python -X utf8 probes/bond3_selector_analysis.py --cache data/p3_cache_val_ep28_b128p128 --vocab .tmp/vocab_weights.pkl --history data/p3_lite0_score_first_ep2_val41745_merged.jsonl --control-limit 256 --out data/your_new_tail_replay.json
```

注意：

- `--history` 需要的是先前 mean/Ranker **逐条配对记录的 JSONL**，上方 archives 可帮助恢复这部分标签和原始基线结果，而不是由旧汇总表临时造谣出来的基线；
- 默认 `tail_quota` 检查网格包含 0、16、32、64、96、101、128，以及相依的 `tailK` 变体；
- 原脚本对退化目标来源和全量 cache 已知样本数有断言；若更改 dataset、split 或语义，应相应重新定义实验，而不是删除断言；
- 新输出必须使用新路径，或严格满足已有记录的 resume 配置；失败记录不能未经审计就强行续接。

## 6. 复现必须核对的规范

请带上每一项实验的：

1. `split`、原始 `chain_id + step` 和 **全局 `cache_index`**；worker-local `sample_i` 不是全局身份；
2. 模型 checkpoint、vocab、代码/API hash；
3. 候选源：固定 clean-cache 还是新 raw-prefix、何种 completed 生成版本；
4. `beam_width`、`top_edits`、`max_actions`、pool cap、prefix/complete mode、`tail_quota` 等参数；
5. 生成后的真实 `execute_candidate`/`apply_checked`、`next_state.signature()` 与去重结果；
6. raw-prefix/full-Δ、合法化次数、真实 apply 数、cache hit 与耗时/峰值内存；
7. stdout/stderr/exception、分片列表、resume 是否连续，以及实际源数据集范围。

### 内存规范

- 不一次性把所有 selected graphs 或候选全物化；
- 使用惰性/流式读取和有界 worker；
- 先有真实进程内存可测量，再开始长任务；
- 本项目目前使用约 **1.75 GiB/worker** 的警戒和分片组总不超过约 **7 GiB** 的控制模式；用户硬要求是总体不超过 **10 GiB**；
- 旧报告中的峰值、耗时、apply 数，必须与相同方法/采样/模型/cache 对应，不能跨阶段作为加料优势。

具体 worker/replay/失败恢复规范见 [Lite-0全量val执行与内存规范](Lite0全量val执行与内存规范.md)。

## 7. 当前不能宣称的复现/成果范围

- 新的联合 full-Δ head 尚未实现/训练，因此没有该模型的训练权重或可复现效果；
- tail 保护尚待全量新策略验证，只有特定的 118 例追踪与同批对照结果；
- CoverageRanker 虽然完成了真实小训练/resume 的流程，但不是已经完成独立大规模覆盖提升评估的 prefix 生产模型；
- “固定缓存 44.92%”、“同源 mean 62.08% / Ranker 67.26%”、“118/118”各自的条件与意义不同，不能拼成无条件的普适准确率；
- 候选入池不等于完整路径搜索、终止或箭头已通过验收；
- `apply_checked` 也发现不了所有意义上的化学合理性或替代机理的可行性；
- 尚未全面验证 Linux/CUDA 上的跨平台一致结果，或是所有历史附件均支持同一第三方开箱环境。

如果外部评审愿意以**可下载/可复查的具体资产**为准，可以优先审阅两个证据 ZIP 及其 hash，而不必先依赖完整内部训练缓存。拆分设计、问题与开放 invitations 见：

- [项目状态](PROJECT_STATUS.md)
- [数据导航](../data/README.md)
- [建议征求](REQUEST_FOR_COMMENTS.md)
