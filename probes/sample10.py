# -*- coding: utf-8 -*-
"""随机抽 10 条 FlowER 链，输出人类可读的逐步反应式。

目的：让人工判断「这些步骤在化学上是不是基元步」。

输出格式（每条链）：
  链 #N（k 步）
    步 1:  反应物  →  产物
            [变化的原子/键 摘要]
"""
import random
import zipfile
from collections import defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
OUT = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\抽检10条.txt"
SEED = 20261129
NLINES = 60000


def short(smi, maxlen=70):
    """去掉显式 H 和 map 号，便于阅读。"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return f"[无法解析] {smi[:maxlen]}"
    try:
        m2 = Chem.RemoveHs(m)
        for a in m2.GetAtoms():
            a.SetAtomMapNum(0)
        s = Chem.MolToSmiles(m2)
        return s if len(s) <= maxlen else s[:maxlen] + "…"
    except Exception:
        return smi[:maxlen]


def canon_map(smi):
    """{map号: (元素, 电荷, 自由基, frozenset(邻居map,键级))}"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    out = {}
    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        nbrs = []
        for b in a.GetBonds():
            o = b.GetOtherAtom(a).GetAtomMapNum()
            if o:
                nbrs.append((o, round(b.GetBondTypeAsDouble(), 2)))
        out[mp] = (a.GetSymbol(), a.GetFormalCharge(),
                   a.GetNumRadicalElectrons(), tuple(sorted(nbrs)))
    return out


def summarize_change(rs, ps):
    """列出这一步变了什么"""
    rm, pm = canon_map(rs), canon_map(ps)
    if rm is None or pm is None:
        return ["[解析失败，无法对比]"]
    lines = []
    for k in sorted(set(rm) & set(pm)):
        r, p = rm[k], pm[k]
        if r == p:
            continue
        elem = r[0]
        bits = []
        if r[1] != p[1]:
            bits.append(f"电荷 {r[1]:+d}→{p[1]:+d}")
        if r[2] != p[2]:
            bits.append(f"自由电子 {r[2]}→{p[2]}")
        rb = dict(r[3])
        pb = dict(p[3])
        for nb in sorted(set(rb) | set(pb)):
            ob, nb_ = rb.get(nb, 0), pb.get(nb, 0)
            if abs(ob - nb_) > 1e-6:
                bits.append(f"键 {k}-{nb}: {ob:g}→{nb_:g}")
        if bits:
            lines.append(f"原子{k}({elem}): " + ", ".join(bits))
    gone = set(rm) - set(pm)
    new = set(pm) - set(rm)
    if gone:
        lines.append("消失原子: " + ",".join(str(x) for x in sorted(gone)))
    if new:
        lines.append("新增原子: " + ",".join(str(x) for x in sorted(new)))
    return lines or ["[未检出变化]"]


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

    # 只取 2-4 步的链（机理的自然尺度）
    cand = [(k, v) for k, v in groups.items() if 2 <= len(v) <= 4]
    random.seed(SEED)
    picks = random.sample(cand, min(10, len(cand)))

    out = []
    out.append("FlowER 随机抽检 10 条链")
    out.append(f"随机种子 {SEED}，候选池 {len(cand)} 条（2–4 步）")
    out.append("阅读提示：SMILES 已去掉显式 H 和 map 号，便于阅读；变化摘要保留 map 号。")
    out.append("")

    for idx, (num, steps) in enumerate(picks, 1):
        out.append("=" * 78)
        out.append(f"链 #{idx}   （FlowER 编号 {num}，共 {len(steps)} 步）")
        out.append("=" * 78)
        for k, st in enumerate(steps, 1):
            try:
                rs, ps = st.split(">>", 1)
            except ValueError:
                out.append(f"  步{k}: [格式异常]")
                continue
            out.append(f"  步 {k}:")
            out.append(f"    反应物: {short(rs)}")
            out.append(f"    产物  : {short(ps)}")
            for line in summarize_change(rs, ps):
                out.append(f"      · {line}")
            out.append("")

    # 同时保存原始 SMILES，便于核对
    out.append("=" * 78)
    out.append("原始 SMILES（带显式 H 和 map 号，前 300 字符）")
    out.append("=" * 78)
    for idx, (num, steps) in enumerate(picks, 1):
        out.append(f"\n[链 #{idx} / {num}]")
        for k, st in enumerate(steps, 1):
            out.append(f"  步{k}: {st[:300]}")

    text = "\n".join(out)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\n[已保存] {OUT}")
    z.close()


if __name__ == "__main__":
    main()
