# -*- coding: utf-8 -*-
"""生成便于阅读的 10 条 FlowER 链检查表。

去掉显式 H 和 map 号，只保留重原子骨架，用箭头文字描述每步变化。
重点是让化学家能一眼判断：「这一步是不是基元步？」
"""
import io
import random
import zipfile
from collections import defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

OUTER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
OUT = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\docs\抽检10条.txt"
SEED = 20261129
NLINES = 60000


def short(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return f"[解析失败] {smi[:60]}"
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def env(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    d = {}
    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        d[mp] = (a.GetSymbol(), a.GetFormalCharge(), a.GetTotalNumHs(),
                 frozenset((b.GetOtherAtom(a).GetAtomMapNum(),
                            round(b.GetBondTypeAsDouble(), 1))
                           for b in a.GetBonds()))
    return d


def describe(rs, ps):
    """用化学语言描述这一步变了什么"""
    re_, pe_ = env(rs), env(ps)
    if re_ is None or pe_ is None:
        return ["[无法解析]"]
    out = []
    keys = set(re_) & set(pe_)

    charge_ch = []
    h_ch = []
    bond_ch = []

    for k in sorted(keys):
        r, p = re_[k], pe_[k]
        if r[1] != p[1]:
            charge_ch.append(f"{k}({r[0]}) 电荷 {r[1]:+d}→{p[1]:+d}")
        if r[2] != p[2]:
            h_ch.append(f"{k}({r[0]}) H数 {r[2]}→{p[2]}")
        rb, pb = dict(r[3]), dict(p[3])
        for nb in sorted(set(rb) | set(pb)):
            ro, po = rb.get(nb, 0), pb.get(nb, 0)
            if abs(ro - po) > 1e-6:
                if nb < k:
                    continue
                act = "成键" if po > ro and ro > 0 else \
                      "新成键" if ro == 0 else \
                      "断键" if po == 0 else \
                      "升键级" if po > ro else "降键级"
                bond_ch.append(f"{k}-{nb} 键级 {ro:g}→{po:g}（{act}）")

    if bond_ch:
        out.append("键变化: " + "; ".join(bond_ch))
    if charge_ch:
        out.append("电荷变化: " + "; ".join(charge_ch))
    if h_ch:
        out.append("H 变化: " + "; ".join(h_ch))
    gone = set(re_) - set(pe_)
    new = set(pe_) - set(re_)
    if gone:
        out.append("消失原子: " + ",".join(str(x) for x in sorted(gone)))
    if new:
        out.append("新增原子: " + ",".join(str(x) for x in sorted(new)))
    return out or ["[无变化]"]


def main():
    outer = zipfile.ZipFile(OUTER)
    inner = zipfile.ZipFile(io.BytesIO(outer.read("data.zip")))
    outer.close()
    groups = defaultdict(list)
    with inner.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= NLINES:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    inner.close()

    cand = [(k, v) for k, v in groups.items() if 2 <= len(v) <= 4]
    random.seed(SEED)
    picks = random.sample(cand, min(10, len(cand)))

    lines = []
    lines.append("=" * 76)
    lines.append("FlowER 随机抽检 10 条链 —— 请判断：这些步是不是「基元步」？")
    lines.append("=" * 76)
    lines.append("")
    lines.append("阅读说明：")
    lines.append("  · SMILES 已去掉显式 H 和 map 号，只留骨架，便于看化学")
    lines.append("  · 每步列出「键变化 / 电荷变化 / H 变化」")
    lines.append("  · 数字 n 是 map 号，同一编号在不同步里是同一个原子")
    lines.append("  · 每条链最后一步是收尾空步（R==P），已标注")
    lines.append("")
    lines.append("判断要点（请在每条链后面打勾或写问题）：")
    lines.append("  [ ] 这一步是否只有一个协同事件（基元步）？")
    lines.append("  [ ] 有没有「两步被合并写成一步」？")
    lines.append("  [ ] 有没有「一步被拆成两步」？")
    lines.append("  [ ] 中间体在化学上是否存在（哪怕是瞬态）？")
    lines.append("")

    for idx, (num, steps) in enumerate(picks, 1):
        lines.append("")
        lines.append("#" * 76)
        lines.append(f"链 #{idx}    （FlowER 内部编号 {num}，共 {len(steps)} 行）")
        lines.append("#" * 76)

        for k, st in enumerate(steps, 1):
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            r_s = short(rs)
            p_s = short(ps)
            if r_s == p_s:
                lines.append(f"\n  步 {k}:  【收尾空步 — 反应物 == 产物，解析时应丢弃】")
                continue
            lines.append(f"\n  步 {k}:")
            lines.append(f"    底物  {r_s}")
            lines.append(f"    产物  {p_s}")
            for d in describe(rs, ps):
                lines.append(f"      · {d}")

        lines.append("")
        lines.append("  我的判断：________________________________")
        lines.append("")

    text = "\n".join(lines)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text[:4000])
    print(f"\n...\n[完整内容已保存] {OUT}")


if __name__ == "__main__":
    main()
