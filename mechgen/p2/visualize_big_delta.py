# -*- coding: utf-8 -*-
"""找出超大 Δ 并渲染成键线式图。

## 目的

用户要亲眼看「大 Δ 长什么样」。
数据里 Δ 规模 >20 的只占 0.05%，需要挑出来可视化。

## 产出

`docs/大Δ图示/` 下：
- `{chain}_{step}_before.png`   Δ 作用前的状态
- `{chain}_{step}_after.png`    Δ 作用后的状态
- `{chain}_{step}_diff.png`     仅显示发生变化的原子/键（高亮）
- `大Δ清单.json`                每个案例的明细

用法：
    python -m mechgen.p2.visualize_big_delta --split val --min-size 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\docs\大Δ图示")
DATA_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def render(g: C.Graph, path: Path,
           highlight_atoms: List[str] = None,
           highlight_bonds: List[Tuple[str, str]] = None,
           w: int = 1400, h: int = 900,
           legend: str = "") -> bool:
    """把 Graph 渲染成键线式 PNG。"""
    m = C.to_rdkit(g)
    if m is None:
        return False

    try:
        Chem.rdDepictor.Compute2DCoords(m)
    except Exception:
        return False

    # 原子高亮
    ha: List[int] = []
    key2idx = {}
    for atom in m.GetAtoms():
        key2idx[f"m{atom.GetAtomMapNum()}"] = atom.GetIdx()
    if highlight_atoms:
        for k in highlight_atoms:
            if k in key2idx:
                ha.append(key2idx[k])

    # 键高亮（注意：成键/断键中的键可能不在当前图里，找不到就跳过）
    # ★ 实测：RDKit 的 highlightBonds 只接受**键索引（int）**，
    #   传 (begin, end) 元组会报
    #   "No registered converter was able to produce a C++ rvalue of type int"
    hb_indices: List[int] = []
    if highlight_bonds:
        for (a, b) in highlight_bonds:
            for bond in m.GetBonds():
                ki = f"m{bond.GetBeginAtom().GetAtomMapNum()}"
                kj = f"m{bond.GetEndAtom().GetAtomMapNum()}"
                if {ki, kj} == {a, b}:
                    hb_indices.append(bond.GetIdx())
                    break

    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = d.drawOptions()
    opts.bondLineWidth = 2
    opts.minFontSize = 11
    opts.maxFontSize = 15
    opts.addStereoAnnotation = False
    opts.clearBackground = True

    try:
        if legend:
            try:
                opts.legendFontSize = 16
                rdMolDraw2D.PrepareAndDrawMolecule(
                    d, m, legend=legend,
                    highlightAtoms=ha, highlightBonds=hb_indices,
                    highlightAtomColors={i: (1.0, 0.75, 0.75) for i in ha},
                    highlightBondColors={i: (1.0, 0.65, 0.65) for i in hb_indices},
                )
            except Exception:
                # legend 中文可能触发字体问题 → 重开画布重画（无 legend）
                opts.legendFontSize = 0
                rdMolDraw2D.PrepareAndDrawMolecule(
                    d, m,
                    highlightAtoms=ha, highlightBonds=hb_indices,
                    highlightAtomColors={i: (1.0, 0.75, 0.75) for i in ha},
                    highlightBondColors={i: (1.0, 0.65, 0.65) for i in hb_indices},
                )
        else:
            rdMolDraw2D.PrepareAndDrawMolecule(
                d, m,
                highlightAtoms=ha, highlightBonds=hb_indices,
                highlightAtomColors={i: (1.0, 0.75, 0.75) for i in ha},
                highlightBondColors={i: (1.0, 0.65, 0.65) for i in hb_indices},
            )
        d.FinishDrawing()
        path.write_bytes(d.GetDrawingText())
        return True
    except Exception as e:
        print(f"    [渲染失败] {path.name}: {type(e).__name__}: {e}")
        return False


def collect_big_deltas(split: str, min_size: int, limit: int
                       ) -> List[Dict[str, Any]]:
    """扫描数据，收集 Δ 规模 >= min_size 的案例。"""
    found: List[Dict[str, Any]] = []

    for rec in read_split(DATA_DIR, split):
        if rec.get("status") == "special_block" or not rec.get("graph0"):
            continue
        g0 = dict_to_graph(rec["graph0"])
        cur = g0
        for i, d in enumerate(rec.get("deltas") or []):
            dd = dict_to_delta(d)
            na, nb = dd.size()
            size = na + nb
            # ★ 每步都要 apply，不能只在 size 够大时才 apply
            nxt, probs = C.apply_checked(cur, dd, strict_valence=False)
            if size >= min_size:
                found.append({
                    "chain_id": rec["chain_id"],
                    "chain_num": (rec.get("provenance") or {}).get(
                        "source_chain_num"),
                    "step": i,
                    "size": size,
                    "n_atom": na,
                    "n_bond": nb,
                    "status": rec["status"],
                    "applies": nxt is not None,
                    "problems": probs[:5],
                    "before_atoms": len(cur.atoms),
                    "before_bonds": len(cur.bonds),
                    "_before": cur,
                    "_delta": dd,
                    "_after": nxt,
                })
            if nxt is None:
                break
            cur = nxt
        if len(found) >= limit:
            break
    return found


def describe(prev: C.Graph, d: C.Delta) -> List[str]:
    """把 Δ 写成可读清单。"""
    out = []
    for (k, chg, rad, nh) in d.atom_changes:
        a = prev.atoms.get(k)
        if a is None:
            out.append(f"原子 {k}（不在当前状态）")
            continue
        bits = []
        if a.charge != chg:
            bits.append(f"电荷 {a.charge:+d}→{chg:+d}")
        if a.radicals != rad:
            bits.append(f"自由基 {a.radicals}→{rad}")
        if a.n_h != nh:
            bits.append(f"H数 {a.n_h}→{nh}")
        if bits:
            out.append(f"{a.elem}{k}: " + ", ".join(bits))
    for (i, j, order) in d.bond_changes:
        old = prev.bonds.get(tuple(sorted((i, j))), 0)
        ei = prev.atoms[i].elem if i in prev.atoms else "?"
        ej = prev.atoms[j].elem if j in prev.atoms else "?"
        if order == 0:
            out.append(f"断键 {ei}{i}-{ej}{j}（原 {old}）")
        elif old == 0:
            out.append(f"成键 {ei}{i}-{ej}{j}（{order}）")
        else:
            out.append(f"键 {ei}{i}-{ej}{j}: {old}→{order}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-size", type=int, default=20)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"扫描 {a.split} 中 Δ 规模 >= {a.min_size} 的案例...")
    cases = collect_big_deltas(a.split, a.min_size, a.limit)
    print(f"找到 {len(cases)} 个\n")

    manifest = []
    for idx, c in enumerate(cases, 1):
        tag = f"{idx:02d}_step{c['step']}_size{c['size']}"
        before, delta, after = c["_before"], c["_delta"], c["_after"]

        changes = describe(before, delta)

        # 用新版对比渲染器（4 张图：before / 破 / after / 成）
        from mechgen.p2.render_delta_pair import save_pair
        pr = save_pair(before, delta, after, out, tag) if after is not None \
            else {"ok": False, "reason": "after 状态不可用"}

        manifest.append({
            "tag": tag,
            "chain_id": c["chain_id"],
            "chain_num": c["chain_num"],
            "step": c["step"],
            "size": c["size"],
            "n_atom": c["n_atom"],
            "n_bond": c["n_bond"],
            "status": c["status"],
            "applies": c["applies"],
            "before": {"atoms": c["before_atoms"], "bonds": c["before_bonds"]},
            "changes": changes,
            "images": pr.get("files", []),
            "render_note": pr.get("reason", c.get("render_note", "")),
            "stats": {k: pr.get(k) for k in
                      ("n_broken", "n_new", "n_up", "n_down")},
        })
        print(f"[{idx}] {tag}")
        print(f"    链 {c['chain_num']} 第 {c['step']} 步  "
              f"{c['before_atoms']} 原子 / {c['before_bonds']} 键")
        print(f"    Δ: {c['n_atom']} 原子 + {c['n_bond']} 键 = {c['size']} 处变化")
        print(f"    可应用: {c['applies']}   "
              f"断{pr.get('n_broken')} 成{pr.get('n_new')} "
              f"升{pr.get('n_up')} 降{pr.get('n_down')}")
        for ch in changes[:6]:
            print(f"      · {ch}")
        if len(changes) > 6:
            print(f"      · …另 {len(changes)-6} 项")
        if pr.get("reason"):
            print(f"    ⚠ {pr['reason']}")
        print()

    (out / "大Δ清单.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写入 {out / '大Δ清单.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
