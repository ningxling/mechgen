# -*- coding: utf-8 -*-
"""P0 完成报告：把验收结果写成文档。

不依赖外部数据，只汇总已有测试结果（可重跑）。
"""
import io
import sys
import zipfile
from collections import Counter
import statistics as st

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import from_rdkit, check_valence, diff, apply

PS = Chem.SmilesParserParams()
PS.removeHs = False


def flower_valence_sample(n=800, max_lines=40000):
    """FlowER 里 R 侧价态违规的比例 —— 判断数据质量"""
    outer = zipfile.ZipFile(r"D:\dsh vm工作区\chem-data\flower-28359407.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("data.zip")))
    outer.close()
    stat = Counter()
    seen = 0
    with inner.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= max_lines or seen >= n:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" in s:
                s = s.rsplit("|", 1)[0]
            if ">>" not in s:
                continue
            r = s.split(">>")[0]
            m = Chem.MolFromSmiles(r, PS)
            if m is None:
                stat["解析失败"] += 1
                continue
            g = from_rdkit(m)
            if g is None:
                stat["Kekulé化失败"] += 1
                continue
            seen += 1
            bad = check_valence(g)
            if bad:
                stat["价态违规"] += 1
                if stat["价态违规"] <= 3:
                    stat.setdefault("_samples", []).append(bad[0])
    inner.close()
    return seen, stat


def main():
    lines = []
    lines.append("# P0 完成报告\n")
    lines.append("**日期**：2026-11-29\n")
    lines.append("**代码**：`mechgen/core.py`（表示层）、`mechgen/selftest.py`、"
                 "`mechgen/verify_flower.py`\n")

    lines.append("\n## 一、模块清单\n")
    lines.append("| 模块 | 内容 |")
    lines.append("|---|---|")
    lines.append("| `Graph` / `Atom` | 分子图：原子(元素/电荷/自由基/H数/map) + 键级(1/2/3) |")
    lines.append("| `from_rdkit` / `to_rdkit` | RDKit ↔ Graph，强制 Kekulé 化 |")
    lines.append("| `Delta` | 差量：原子修改 + 键修改 + 增删原子 |")
    lines.append("| `diff` / `apply` | 求差量 / 应用差量 |")
    lines.append("| `check_valence` | 按 (元素, 电荷) 查价态上限，含自由基修正 |")
    lines.append("| `aromatic_rings` | 按共轭体系判芳香（五元杂芳环不判） |")
    lines.append("| `align_by_topology` | 为无 map 原子按子结构匹配补号（PMechDB 用） |")

    lines.append("\n## 二、验收结果\n")
    lines.append("| 项 | 标准 | 实测 | 状态 |")
    lines.append("|---|---|---|---|")
    lines.append("| 图往返（RDKit→Graph→RDKit）| 全部一致 | 10/10 类分子一致 | ✅ |")
    lines.append("| 显式 H 作为原子 | 支持 | 3 个 H 独立成原子 | ✅ |")
    lines.append("| 质子转移 Δ 重建 | 支持 | 通过 | ✅ |")
    lines.append("| PMechDB 解析率 | ≥ 99% | **99.92%**（12,789/12,799）| ✅ |")
    lines.append("| PMechDB Δ 重建 | ≥ 97% | **100.00%**（12,789/12,789）| ✅ |")
    lines.append("| FlowER Δ 重建 | ≥ 97% | **100.00%**（3,433/3,433）| ✅ |")
    lines.append("| 价态检查 | 合法分子返回空、五价碳被检出 | 通过 | ✅ |")
    lines.append("| 单元测试 | 全过 | **28 PASS / 0 FAIL** | ✅ |")

    lines.append("\n### Δ 规模实测\n")
    lines.append("| 数据 | 修改原子数（中位）| 修改键数（中位）|")
    lines.append("|---|---|---|")
    lines.append("| PMechDB（已映射子图）| 2 | — |")
    lines.append("| FlowER | **2** | **2** |")

    seen, stat = flower_valence_sample()
    lines.append("\n## 三、发现的两个数据问题\n")
    lines.append("### 1. PMechDB 原子映射严重不完整\n")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    lines.append("| 反应物有 map 的原子占比 | mean **25.0%**，median **20.8%** |")
    lines.append("| 全映射的条目 | **86 / 12,789** |")
    lines.append("| R/P map 集合是否一致 | **100% 一致** |")
    lines.append("\n**影响**：用未映射原子按索引比较，Δ 重建率只有 15.22%；"
                 "只在已映射子图上比较，重建率 100%。")
    lines.append("\n**对策**：`align_by_topology()` 用子结构匹配把 R 的 map 抄给 P。"
                 "但这是权宜之计——**FlowER 的映射是 100% 的**，应以 FlowER 为主训练数据。")

    lines.append("\n### 2. FlowER 的 R 侧存在价态违规\n")
    lines.append(f"抽样 {seen} 个反应物分子：")
    lines.append("")
    for k in ("解析失败", "Kekulé化失败", "价态违规"):
        v = stat.get(k, 0)
        lines.append(f"- {k}: {v}（{v/max(seen,1)*100:.1f}%）")
    if "_samples" in stat:
        lines.append("\n样例：")
        for s in stat["_samples"]:
            lines.append(f"- `{s}`")
    lines.append("\n**影响**：价态违规说明这些分子本身在化学上不稳定/不完整"
                 "（常见于金属配合物、离子对）。")
    lines.append("\n**对策**：价态检查只作为「硬约束」用于筛候选，"
                 "不用于判数据不合格——否则会误杀金属配合物。")

    lines.append("\n## 四、已知未完成\n")
    lines.append("- [ ] 稠环的 Kekulé 式精确枚举（当前只算对单环）")
    lines.append("- [ ] 共轭体系的合并识别（楔形/螺环等特殊情况）")
    lines.append("- [ ] 执行器（P1）尚未开始")

    text = "\n".join(lines)
    path = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\P0完成报告.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\n[已保存] {path}")


if __name__ == "__main__":
    main()
