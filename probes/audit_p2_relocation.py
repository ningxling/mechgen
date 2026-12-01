# -*- coding: utf-8 -*-
"""「再芳香化取代基换位」检测器的对抗性测试。

★ 本检测器的设计吸取了三次超报的教训，所以**阴性对照和阳性对照同等重要**：

阳性对照（必须命中，已渲染 + 原始 SMILES 双重确证）：
  P1  test 链25661 第5步  Friedel-Crafts α-Wheland 配 β-产物
  P2  val  链2600  第8步  硝化 C5-中间体配 C3-产物

阴性对照（必须不命中，都是合法化学）：
  N1  val 链38  第0步  过酸对异喹啉的 N-氧化（氧转移）
  N2  val 链13         Williamson 醚合成两条竞争路径给同一产物
  N3  val 链1475 第1步 曾被宽判据误报
  N4  构造：SNAr（sp3 碳无 H，expel 离去基团）
  N5  构造：retro-Friedel-Crafts（取代基作为独立碎片离去）

其他：
  D1  检出率量级合理（~0.02%，不是宽判据的 28%）
  D2  退化输入不崩
  D3  确定性

用法：
    python probes/audit_p2_relocation.py [--data-dir <检查点>]
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.detect_substituent_relocation import detect, sp3_ring_carbons
from mechgen.p2.flower import _g
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

CK = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\checkpoints"
          r"\before_resonance_v3\flower")

PASS = 0
FAIL = 0
ISSUES = []


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(sev, n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, n, d))
    print(f"  [{sev}] {n}  {d}")


def step_at(data_dir, split, chain, step):
    for rec in read_split(str(data_dir), split):
        if (rec.get("provenance") or {}).get("source_chain_num") != chain:
            continue
        cur = dict_to_graph(rec["graph0"])
        for i, x in enumerate(rec.get("deltas") or []):
            dd = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, dd, strict_valence=False)
            if nxt is None:
                return None
            if i == step:
                return cur, nxt, sum(dd.size())
            cur = nxt
        return None
    return None


def positives(dd):
    print("\n=== 阳性对照（必须命中）===")
    for split, cn, st, label in (("test", "25661", 5, "Friedel-Crafts α配β"),
                                 ("val", "2600", 8, "硝化 C5配C3")):
        r = step_at(dd, split, cn, st)
        if r is None:
            bad("严重", f"P {cn} 取样失败", "")
            continue
        before, after, size = r
        hits = detect(before, after)
        if hits:
            ok(f"{split} 链{cn} 第{st}步 命中（{label}）",
               f"Δ={size}, {hits[0]['group']} {hits[0]['old_host']}→{hits[0]['new_host']}")
        else:
            bad("严重", f"P {split} 链{cn} 第{st}步 未命中", label)


def negatives(dd):
    print("\n=== 阴性对照（必须不命中）===")
    for split, cn, st, label in (("val", "38", 0, "N-氧化（氧转移）"),
                                 ("val", "1475", 1, "宽判据曾误报")):
        r = step_at(dd, split, cn, st)
        if r is None:
            bad("中", f"N {cn} 取样失败", "")
            continue
        before, after, _ = r
        hits = detect(before, after)
        if not hits:
            ok(f"val 链{cn} 第{st}步 未命中（{label}）")
        else:
            bad("严重", f"N val 链{cn} 第{st}步 误命中", f"{label}: {hits}")

    # 链13：整条链的所有原始步都不应命中
    n_hit = 0
    n_step = 0
    for rec in read_split(str(dd), "val"):
        if (rec.get("provenance") or {}).get("source_chain_num") != "13":
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            dd2 = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, dd2, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original":
                n_step += 1
                if detect(cur, nxt):
                    n_hit += 1
            cur = nxt
        break
    if n_step and n_hit == 0:
        ok(f"val 链13 全 {n_step} 个原始步未命中（Williamson 竞争路径）")
    elif not n_step:
        bad("中", "N 链13 无原始步", "")
    else:
        bad("严重", "N val 链13 误命中", f"{n_hit}/{n_step}")


def constructed_negatives():
    print("\n=== 构造阴性对照 ===")
    # N4 SNAr：Meisenheimer 的 sp3 碳带 Nu 和 LG，**没有 H**
    #   直接用图构造，避免 SMILES 价态问题
    #   六元环 C1..C6；C1 带 F(LG) 和 O(Nu)，无 H → expel F⁻ 后芳香化
    def mk(expel: bool):
        atoms = {}
        for i in range(1, 7):
            atoms[f"m{i}"] = C.Atom(elem="C", map_id=i)
        atoms["m7"] = C.Atom(elem="F", map_id=7,
                             charge=-1 if expel else 0)
        atoms["m8"] = C.Atom(elem="O", map_id=8)
        atoms["m9"] = C.Atom(elem="C", map_id=9)
        bonds = {}
        # 环：expel 前 C1 是 sp3（全单键），expel 后交替双键
        order = [1, 2, 1, 2, 1, 2] if expel else [1, 1, 1, 1, 1, 1]
        for i in range(6):
            a, b = f"m{i+1}", f"m{(i+1)%6+1}"
            bonds[(a, b)] = order[i]
        if not expel:
            bonds[("m1", "m7")] = 1        # C1–F 还在
        bonds[("m1", "m8")] = 1            # C1–O(Nu)
        bonds[("m8", "m9")] = 1            # O–CH3
        return C.Graph(atoms=atoms, bonds=bonds)

    r, p = mk(False), mk(True)
    sp3r = sp3_ring_carbons(r)
    if "m1" not in sp3r:
        bad("中", "N4 构造无效", f"C1 未被识别为 sp3 环碳: {sp3r}")
    else:
        hits = detect(r, p)
        if not hits:
            ok("SNAr（sp3 碳无 H，expel 离去基团）未命中")
        else:
            bad("严重", "N4 SNAr 误命中", str(hits))

    # N5 retro-FC：取代基作为独立碎片离去
    r = _g("[H:1][C:2]1([C:3](=[O:4])[C:5]([H:6])([H:7])[H:8])"
           "[C:9]([H:10])=[C:11]([H:12])[C:13]([H:14])=[C:15]([H:16])[C:17]1=[O:18]")
    p = _g("[H:1][C:2]1=[C:9]([H:10])[C:11]([H:12])=[C:13]([H:14])"
           "[C:15]([H:16])=[C:17]1[O:18].[C:3](=[O:4])[C:5]([H:6])([H:7])[H:8]")
    if r is None or p is None:
        print("  [跳过] retro-FC 测试分子解析失败")
    else:
        hits = detect(r, p)
        if not hits:
            ok("retro-FC（取代基成独立碎片）未命中")
        else:
            bad("严重", "N5 retro-FC 误命中", str(hits))


def rate_check(dd):
    print("\n=== D1. 检出率量级 ===")
    n = 0
    hit = 0
    for rec in read_split(str(dd), "val"):
        if not rec.get("graph0"):
            continue
        cur = dict_to_graph(rec["graph0"])
        for x in (rec.get("deltas") or []):
            dd2 = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, dd2, strict_valence=False)
            if nxt is None:
                break
            if x.get("kind") == "original":
                n += 1
                if detect(cur, nxt):
                    hit += 1
            cur = nxt
    pct = hit / max(n, 1) * 100
    print(f"    val 原始步 {n:,}，命中 {hit}（{pct:.3f}%）")
    if pct < 0.5:
        ok("检出率在 0.5% 以下（窄判据，非宽判据的 28%）")
    else:
        bad("严重", "D1 检出率异常偏高", f"{pct:.3f}% — 可能又在超报")


def degenerate():
    print("\n=== D2. 退化输入不崩 ===")
    e = C.Graph(atoms={}, bonds={})
    one = C.Graph(atoms={"m1": C.Atom(elem="C", map_id=1)}, bonds={})
    for lbl, (a, b) in (("空图", (e, e)), ("单原子", (one, one))):
        try:
            detect(a, b)
            ok(f"{lbl}: 不崩")
        except Exception as ex:
            bad("严重", f"D2 {lbl} 崩溃", f"{type(ex).__name__}: {ex}")


def determinism(dd):
    print("\n=== D3. 确定性 ===")
    r = step_at(dd, "val", "2600", 8)
    if r is None:
        bad("中", "D3 取样失败", "")
        return
    before, after, _ = r
    sigs = {repr(detect(before, after)) for _ in range(5)}
    if len(sigs) == 1:
        ok("同一输入跑 5 次结果一致")
    else:
        bad("严重", "D3 结果不确定", "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(CK))
    a = ap.parse_args(argv)
    dd = Path(a.data_dir)
    if not dd.exists():
        print(f"数据目录不存在: {dd}")
        return 2
    print("=" * 70)
    print("再芳香化取代基换位 检测器 对抗性测试")
    print(f"数据源: {dd}")
    print("=" * 70)
    for fn, arg in ((positives, dd), (negatives, dd),
                    (constructed_negatives, None), (rate_check, dd),
                    (degenerate, None), (determinism, dd)):
        try:
            fn(arg) if arg is not None else fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()
    print("\n" + "=" * 70)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 70)
    for sev, n, d in ISSUES:
        print(f"  [{sev}] {n}  {d}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
