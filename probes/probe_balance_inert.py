# -*- coding: utf-8 -*-
"""配平判定法实测：抵消的组分里，多少是溶剂、多少是催化剂？

规则（用户提出）：
  在配平方程式中「没出现」（即 R 侧 P 侧同时存在、净计量为 0）的组分 → 惰性候选。

问题：催化剂同样净计量为 0（Pd 循环前后相同），也会被判为惰性。
      两者只能靠「中间步骤里它变没变」区分。

本脚本测：
  A. 每条链有多少组分净计量为 0
  B. 这些组分里，有多少在「每一步」都原样出现（→ 真溶剂）
     有多少只出现在部分步骤（→ 形式有变化，疑似催化剂）
"""
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 60000
MAX_CHAINS = 1500


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(m))
    except Exception:
        return None


def comps(smi_side):
    out = []
    for c in smi_side.split("."):
        if not c:
            continue
        cn = canon(c)
        if cn:
            out.append(cn)
    return out


def main():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= NLINES:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    stat = Counter()
    chains = 0
    all_steps_count = Counter()

    for num, steps in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        # 去掉收尾空步
        real = []
        for st in steps:
            if ">>" not in st:
                continue
            r, p = st.split(">>", 1)
            if canon(r) != canon(p):
                real.append((r, p))
        if len(real) < 2:
            continue
        chains += 1

        r0 = set(comps(real[0][0]))
        plast = set(comps(real[-1][1]))
        cancel = r0 & plast          # 两端都有 → 净计量 0
        consumed = r0 - plast        # 只在左侧
        produced = plast - r0        # 只在右侧

        stat["两端都有的组分(净计量0)"] += len(cancel)
        stat["只在左侧(被消耗)"] += len(consumed)
        stat["只在右侧(新生成)"] += len(produced)

        # 对净计量 0 的组分：看它在「每一步」都出现吗
        n_steps = len(real)
        for comp in cancel:
            appear = 0
            for (r, p) in real:
                if comp in set(comps(r)) | set(comps(p)):
                    appear += 1
            if appear == n_steps:
                stat["净计量0 且 每步都在（真溶剂）"] += 1
            else:
                stat["净计量0 但 某步缺席（疑似催化剂）"] += 1
            all_steps_count[appear] += 1

    print(f"统计链数: {chains}\n")
    for k in ("两端都有的组分(净计量0)", "只在左侧(被消耗)", "只在右侧(新生成)",
              "净计量0 且 每步都在（真溶剂）",
              "净计量0 但 某步缺席（疑似催化剂）"):
        print(f"  {k:<34} {stat[k]:>6}")

    tot = stat["两端都有的组分(净计量0)"]
    if tot:
        a = stat["净计量0 且 每步都在（真溶剂）"]
        b = stat["净计量0 但 某步缺席（疑似催化剂）"]
        print(f"\n净计量 0 的组分中：")
        print(f"  每步都在（可安全判惰性）  {a} ({a/tot*100:.1f}%)")
        print(f"  某步缺席（不能直接判惰性） {b} ({b/tot*100:.1f}%)")
    print(f"\n「出现步数」分布（步数→组分数）:")
    for k in sorted(all_steps_count)[:12]:
        print(f"   出现在 {k} 步: {all_steps_count[k]}")


if __name__ == "__main__":
    main()
