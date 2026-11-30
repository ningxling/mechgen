# -*- coding: utf-8 -*-
"""把「一步 Δ」渲染成可读的对比图。

## 解决原版的三个问题

1. **布局不一致**：RDKit 对每个分子独立算 2D 坐标，before/after 位置完全不同，
   没法直观对比 → 用 map 号把 after 的坐标对齐到 before
2. **显式 H 太乱**：FlowER 全显式 H，一张图几百个 H 标签 → 删掉「没参与变化的 H」
3. **变化看不出来**：只高亮不区分方向 → 按键级升降/成键/断键分色

## 配色约定

| 颜色 | 含义 |
|---|---|
| 红 | 键级上升（单→双） |
| 蓝 | 键级下降（双→单） |
| 绿 | 新成键 |
| 橙 | 断键 |
| 紫圈 | 电荷/自由基变化 |
| 青圈 | 参与变化的 H |

用法：
    python -m mechgen.p2.render_delta_pair <chain_id> <step>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

DATA_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")
OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\docs\大Δ图示")

COL_UP = (0.85, 0.10, 0.10)      # 键级上升
COL_DOWN = (0.10, 0.25, 0.85)    # 键级下降
COL_NEW = (0.10, 0.60, 0.15)     # 成键
COL_BREAK = (0.95, 0.50, 0.05)   # 断键
COL_ATOM = (0.55, 0.20, 0.75)    # 原子属性变化
COL_H = (0.10, 0.65, 0.75)       # 参与的 H


def _keys_to_drop_h(before: C.Graph, delta: C.Delta) -> set:
    """要删掉的 H：没参与任何变化的 H 原子。"""
    involved = set()
    for (k, *_r) in delta.atom_changes:
        involved.add(k)
    for (i, j, o) in delta.bond_changes:
        involved.add(i)
        involved.add(j)
    drop = set()
    for k, a in before.atoms.items():
        if a.elem == "H" and k not in involved:
            drop.add(k)
    return drop


def make_pair(before: C.Graph, delta: C.Delta, after: C.Graph
              ) -> Tuple[Optional[Chem.Mol], Optional[Chem.Mol], Dict]:
    """构造用于对比的两个 RDKit 分子（坐标对齐、精简 H、带变化信息）。"""
    drop = _keys_to_drop_h(before, delta)

    def to_mol(g: C.Graph) -> Optional[Chem.Mol]:
        m = C.to_rdkit(g)
        if m is None:
            return None
        if drop:
            # 用 map 号定位要删的原子（倒序删索引）
            idxs = []
            for atom in m.GetAtoms():
                if f"m{atom.GetAtomMapNum()}" in drop:
                    idxs.append(atom.GetIdx())
            if idxs:
                em = Chem.RWMol(m)
                for i in sorted(idxs, reverse=True):
                    em.RemoveAtom(i)
                m = em.GetMol()
                try:
                    Chem.SanitizeMol(m)
                except Exception:
                    m = C.to_rdkit(g)       # 净化失败就退回完整分子
                    if m is None:
                        return None
        return m

    mb = to_mol(before)
    ma = to_mol(after)
    if mb is None or ma is None:
        return None, None, {}
    return mb, ma, {"dropped_h": len(drop)}


def align_coords(template: Chem.Mol, target: Chem.Mol) -> bool:
    """把 target 的坐标按 map 号对齐到 template。"""
    try:
        AllChem.Compute2DCoords(template)
    except Exception:
        return False
    tc = template.GetConformer()
    pos = {}
    for atom in template.GetAtoms():
        p = tc.GetAtomPosition(atom.GetIdx())
        pos[atom.GetAtomMapNum()] = (p.x, p.y, p.z)

    conf = Chem.Conformer(target.GetNumAtoms())
    ok = 0
    for atom in target.GetAtoms():
        mp = atom.GetAtomMapNum()
        if mp in pos:
            conf.SetAtomPosition(atom.GetIdx(), pos[mp])
            ok += 1
        else:
            return False
    if ok != target.GetNumAtoms():
        return False
    target.RemoveAllConformers()
    target.AddConformer(conf, assignId=True)
    return True


def _trim_h(m: Chem.Mol, g: C.Graph, delta: C.Delta) -> Optional[Chem.Mol]:
    """删掉不参与任何变化的 H，让图清爽。

    用 map 号定位（不依赖索引），失败则返回原分子。
    """
    involved = set()
    for (k, *_r) in delta.atom_changes:
        involved.add(k)
    for (i, j, o) in delta.bond_changes:
        involved.add(i)
        involved.add(j)

    drop = set()
    for k, a in g.atoms.items():
        if a.elem == "H" and k not in involved:
            drop.add(k)
    if not drop:
        return m

    idxs = []
    for atom in m.GetAtoms():
        if f"m{atom.GetAtomMapNum()}" in drop:
            idxs.append(atom.GetIdx())
    if not idxs:
        return m
    try:
        em = Chem.RWMol(m)
        for i in sorted(idxs, reverse=True):
            em.RemoveAtom(i)
        out = em.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return m


def kekulize_copy(m: Chem.Mol) -> Chem.Mol:
    """复制一份并 Kekulize，得到确定的单/双键（避免 1.5 芳香键的歧义）。

    ★ 为什么必须：RDKit 的 GetBondTypeAsDouble() 对芳香键返回 1.5，
      与 Δ 里的 order=1/2 比较会产生错误方向判断
      （实测把整个苯环都标成「键级下降」）。
    """
    m2 = Chem.Mol(m)
    try:
        Chem.Kekulize(m2, clearAromaticFlags=True)
    except Exception:
        pass
    return m2


def _bond_index_by_map(m: Chem.Mol, a: str, b: str) -> Optional[int]:
    ia = ib = None
    for atom in m.GetAtoms():
        k = f"m{atom.GetAtomMapNum()}"
        if k == a:
            ia = atom.GetIdx()
        elif k == b:
            ib = atom.GetIdx()
    if ia is None or ib is None:
        return None
    bond = m.GetBondBetweenAtoms(ia, ib)
    return bond.GetIdx() if bond else None


def classify_bonds(mb: Chem.Mol, ma: Chem.Mol, delta: C.Delta
                   ) -> Dict[str, object]:
    """对比 before/after 两个分子，把键变化分成 4 类。

    ★ 关键：必须同时看两端实际分子，而不是只看 Δ 里的 order 字段。
      之前只看一端导致：
        - 新成键（after 里才有）被判成「无变化」（old==order）
        - 断键（before 里才有）定位不到索引

    返回 dict:
        up_idx_b / down_idx_b / broken_idx_b   在 before 分子上的键索引
        up_idx_a / down_idx_a / new_idx_a      在 after  分子上的键索引
        colors_b / colors_a                    着色
    """
    mkb = kekulize_copy(mb)
    mka = kekulize_copy(ma)

    def order_in(m: Chem.Mol, i: str, j: str) -> Tuple[int, Optional[int]]:
        bi = _bond_index_by_map(m, i, j)
        if bi is None:
            return 0, None
        return int(round(m.GetBondWithIdx(bi).GetBondTypeAsDouble())), bi

    broken: List[Tuple[str, str]] = []
    formed: List[Tuple[str, str]] = []
    up: List[Tuple[str, str]] = []
    down: List[Tuple[str, str]] = []

    for (i, j, _order) in delta.bond_changes:
        ob, bi_b = order_in(mkb, i, j)
        oa, bi_a = order_in(mka, i, j)
        if ob > 0 and oa == 0:
            broken.append((i, j))
        elif ob == 0 and oa > 0:
            formed.append((i, j))
        elif ob > 0 and oa > 0 and oa != ob:
            (up if oa > ob else down).append((i, j))

    def idxs(m: Chem.Mol, pairs) -> List[int]:
        out = []
        for (i, j) in pairs:
            bi = _bond_index_by_map(m, i, j)
            if bi is not None:
                out.append(bi)
        return out

    up_b = idxs(mkb, up)
    down_b = idxs(mkb, down)
    brk_b = idxs(mkb, broken)
    up_a = idxs(mka, up)
    down_a = idxs(mka, down)
    new_a = idxs(mka, formed)

    col_b: Dict[int, tuple] = {}
    for i in down_b:
        col_b[i] = COL_DOWN
    for i in brk_b:
        col_b[i] = COL_BREAK
    col_a: Dict[int, tuple] = {}
    for i in up_a:
        col_a[i] = COL_UP
    for i in new_a:
        col_a[i] = COL_NEW

    return {
        "up_b": up_b, "down_b": down_b, "broken_b": brk_b,
        "up_a": up_a, "down_a": down_a, "new_a": new_a,
        "colors_b": col_b, "colors_a": col_a,
        "n_broken": len(brk_b), "n_new": len(new_a),
        "n_up": len(up_b), "n_down": len(down_b),
    }


def draw(m: Chem.Mol, path: Path, w: int, h: int,
         hi_atoms: List[int], hi_bonds: List[int],
         atom_colors: Dict[int, tuple], bond_colors: Dict[int, tuple],
         legend: str = "") -> bool:
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.bondLineWidth = 3
    o.minFontSize = 13
    o.maxFontSize = 17
    o.clearBackground = True
    o.addStereoAnnotation = False
    if legend:
        o.legendFontSize = 20
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(
            d, m, legend=legend,
            highlightAtoms=hi_atoms, highlightBonds=hi_bonds,
            highlightAtomColors=atom_colors,
            highlightBondColors=bond_colors,
        )
        d.FinishDrawing()
        path.write_bytes(d.GetDrawingText())
        return True
    except Exception as e:
        print(f"  [渲染失败] {path.name}: {type(e).__name__}: {e}")
        return False


def _atom_hits(m: Chem.Mol, delta: C.Delta
               ) -> Tuple[List[int], Dict[int, tuple], List[str]]:
    """原子高亮：属性变化的原子 + 参与键变化的显式 H。"""
    hi: List[int] = []
    colors: Dict[int, tuple] = {}
    changed_keys = {k for (k, *_r) in delta.atom_changes}
    h_keys = set()
    for (i, j, o) in delta.bond_changes:
        h_keys.add(i)
        h_keys.add(j)

    for atom in m.GetAtoms():
        key = f"m{atom.GetAtomMapNum()}"
        idx = atom.GetIdx()
        if key in changed_keys:
            hi.append(idx)
            colors[idx] = COL_ATOM
        elif key in h_keys and atom.GetSymbol() == "H":
            hi.append(idx)
            colors[idx] = COL_H
    return hi, colors, sorted(changed_keys)


def save_pair(before: C.Graph, delta: C.Delta, after: Optional[C.Graph],
              out_dir: Path, tag: str, size=(1700, 1100)) -> Dict:
    """存 4 张图：

        A_before   before 自己的布局（参考）
        C_breaking before 布局上标「断键(橙) + 键级下降(蓝)」
        B_after    after 自己的布局（参考）
        D_forming  after 布局上标「成键(绿) + 键级上升(红)」

    ★ 为什么**不**做坐标对齐（2026-11-30 实测）：
      强制把 after 套到 before 的坐标上，会让「新形成的键」变成横跨整个
      屏幕的长线（因为两个原子在 before 布局里相距很远），图完全不可读。
      各自布局虽然位置不同，但每张图内部清晰，配合变化清单足够理解。

    ★ 若 after 无法转 RDKit（价态违规等），**仍输出 before 的两张图**，
      并记录原因到 `reason`——不能让「after 画不出来」连带丢掉 before。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    res: Dict[str, object] = {"ok": True}
    files: List[str] = []
    w, h = size

    def prep(g: C.Graph):
        m = C.to_rdkit(g)
        if m is None:
            return None
        m = _trim_h(m, g, delta)
        if m is None:
            return None
        try:
            AllChem.Compute2DCoords(m)
        except Exception:
            pass
        return m

    mb = prep(before)
    if mb is None:
        return {"ok": False, "reason": "before 状态无法转 RDKit"}

    ma = prep(after) if after is not None else None

    # A) before 原始
    pA = out_dir / f"{tag}_A_before.png"
    if draw(mb, pA, w, h, [], [], {}, {}, legend="BEFORE"):
        files.append(pA.name)

    # C) before 上标「断键 + 键级下降」
    if ma is not None:
        cls = classify_bonds(mb, ma, delta)
    else:
        cls = {"down_b": [], "broken_b": [], "colors_b": {},
               "up_a": [], "new_a": [], "colors_a": {},
               "n_broken": None, "n_new": None, "n_up": None, "n_down": None}
        res["reason"] = "after 状态无法转 RDKit（价态违规），只画 before"
        res["ok"] = True

    hi_ab, ac_b, _ = _atom_hits(mb, delta)
    bonds_b = sorted(set(cls.get("down_b") or []) | set(cls.get("broken_b") or []))
    colors_b = {i: cls["colors_b"][i] for i in bonds_b
                if i in (cls.get("colors_b") or {})}
    pC = out_dir / f"{tag}_C_breaking.png"
    if draw(mb, pC, w, h, hi_ab, bonds_b, ac_b, colors_b,
            legend=("WHAT BREAKS:  ORANGE=broken   BLUE=order down   "
                    "PURPLE=atom change   CYAN=H moved")):
        files.append(pC.name)

    if ma is not None:
        # B) after 原始
        pB = out_dir / f"{tag}_B_after.png"
        if draw(ma, pB, w, h, [], [], {}, {}, legend="AFTER"):
            files.append(pB.name)

        # D) after 上标「成键 + 键级上升」
        hi_aa, ac_a, _ = _atom_hits(ma, delta)
        bonds_a = sorted(set(cls.get("up_a") or []) | set(cls.get("new_a") or []))
        colors_a = {i: cls["colors_a"][i] for i in bonds_a
                    if i in (cls.get("colors_a") or {})}
        pD = out_dir / f"{tag}_D_forming.png"
        if draw(ma, pD, w, h, hi_aa, bonds_a, ac_a, colors_a,
                legend=("WHAT FORMS:  RED=order up   GREEN=new bond   "
                        "PURPLE=atom change   CYAN=H moved")):
            files.append(pD.name)

    res["files"] = files
    for k in ("n_broken", "n_new", "n_up", "n_down"):
        if k in cls:
            res[k] = cls[k]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="val")
    ap.add_argument("--chain", required=True, help="source_chain_num")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)

    out = Path(a.out)
    target_rec = None
    for rec in read_split(DATA_DIR, a.split):
        if (rec.get("provenance") or {}).get("source_chain_num") == a.chain:
            target_rec = rec
            break
    if target_rec is None:
        print(f"找不到链 {a.chain}")
        return 1

    cur = dict_to_graph(target_rec["graph0"])
    for i, d in enumerate(target_rec["deltas"]):
        dd = dict_to_delta(d)
        nxt, _ = C.apply_checked(cur, dd, strict_valence=False)
        if i == a.step:
            if nxt is None:
                print(f"第 {a.step} 步无法 apply")
                return 1
            tag = f"chain{a.chain}_step{a.step}"
            res = save_pair(cur, dd, nxt, out, tag)
            print(f"{tag}: {res}")
            return 0 if res.get("ok") else 1
        if nxt is None:
            print(f"第 {i} 步中断")
            return 1
        cur = nxt
    print(f"链只有 {len(target_rec['deltas'])} 步")
    return 1


if __name__ == "__main__":
    sys.exit(main())
