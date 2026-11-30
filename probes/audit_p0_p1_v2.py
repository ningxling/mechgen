# -*- coding: utf-8 -*-
"""P0/P1 对抗性审计 v2：验证已修隐患，并继续找新的。

## 第一轮发现并已修（2026-11-29）

| # | 隐患 | 修法 |
|---|---|---|
| S1 | map 号重复 → 原子静默丢失 | `check_rdkit_maps()` + `from_rdkit` 拒绝 |
| S5a | `check_valence` 对 1.5 键级不报错（1.5+1.5=3 冒充合法价态 3）| 新增 `check_bond_orders()`，价态检查前置 |
| S5b | `to_rdkit` 遇非法键级抛 KeyError | 改为前置校验 + 返回 None |
| S4 | `diff(None, x)` 崩溃 | 改为抛 ValueError 并说明原因（不静默返回空） |
| S8 | 自环图被 `apply_checked` 接受 | 入口加 `check_bond_orders` |

## 第二轮继续找

S11. 修复是否真的生效（回归验证）
S12. `element_tally` 对 H 原子 key 的处理
S13. `from_rdkit` 的 `#idx` key 在原子顺序变化时是否稳定
S14. `apply` 遇重复 bond_changes
S15. `_ensure_full_mapping` 的 start 参数边界
S16. 大分子性能（会不会 O(n²) 爆炸）
S17. Graph 相等性判断（signature 是否足够）
S18. 自由基与电荷同时存在时的记账
"""
import sys
import time
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          check_bond_orders, check_rdkit_maps, check_valence,
                          diff, element_tally, from_rdkit, graph_smiles,
                          to_rdkit, total_charge, _ensure_full_mapping)
from mechgen.executor import materialize_h

PS = Chem.SmilesParserParams()
PS.removeHs = False

FOUND = []
PASS = 0


def ok(name):
    global PASS
    PASS += 1
    print(f"  [OK] {name}")


def report(sev, name, detail):
    FOUND.append((sev, name, detail))
    print(f"  [{sev}] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def s11_verify_fixes():
    print("\n=== S11. 第一轮修复是否生效 ===")

    # S1: map 重复必须被拒
    m = Chem.MolFromSmiles("[CH3:1][CH2:1][OH:3]", PS)
    bad = check_rdkit_maps(m)
    if bad:
        ok(f"check_rdkit_maps 检出重复: {bad[0][:40]}")
    else:
        report("严重", "S11 map 重复未被检出", "check_rdkit_maps 返回空")
    if from_rdkit(m) is None:
        ok("from_rdkit 拒绝 map 重复的分子")
    else:
        report("严重", "S11 from_rdkit 仍接受 map 重复", "")

    # S5a: 1.5 键级必须被 check_valence 报出
    r = g("C1=CC=CC=C1")
    if r:
        bad_g = r.copy()
        pair = list(bad_g.bonds)[0]
        bad_g.bonds[pair] = 1.5
        cv = check_valence(bad_g)
        cb = check_bond_orders(bad_g)
        if cb and any("键级" in x for x in cb):
            ok(f"check_bond_orders 检出 1.5: {cb[0][:40]}")
        else:
            report("严重", "S11 check_bond_orders 未检出 1.5", str(cb))
        if cv:
            ok("check_valence 汇总后也报出（含键级问题）")
        else:
            report("严重", "S11 check_valence 仍未报 1.5", "")

    # S5b: to_rdkit 不抛异常
    if r:
        bad_g = r.copy()
        bad_g.bonds[list(bad_g.bonds)[0]] = 1.5
        try:
            out = to_rdkit(bad_g)
            if out is None:
                ok("to_rdkit 对非法键级返回 None（不抛异常）")
            else:
                report("中", "S11 to_rdkit 仍返回分子", "")
        except Exception as e:
            report("严重", "S11 to_rdkit 仍抛异常", type(e).__name__)

    # S4: diff(None, g) 应抛 ValueError 且信息清楚
    r2 = g("CC")
    try:
        diff(None, r2)
        report("中", "S11 diff(None) 未抛错", "静默通过了")
    except ValueError as e:
        if "None" in str(e):
            ok(f"diff(None) 抛 ValueError 且信息清楚")
        else:
            report("低", "S11 diff(None) 抛错但信息不清", str(e)[:60])
    except Exception as e:
        report("低", "S11 diff(None) 抛了别的异常", type(e).__name__)

    # S8: 自环图应被 apply_checked 拒绝
    loop = Graph({"m1": Atom("C", 0, 0, 4, 1)}, {("m1", "m1"): 1})
    out, prob = apply_checked(loop, Delta())
    if out is None and prob:
        ok("自环图被 apply_checked 拒绝")
    else:
        report("中", "S11 自环图仍被接受", "")


def s12_element_tally():
    print("\n=== S12. element_tally 对 H 的处理 ===")
    # H 原子本身
    m = Chem.MolFromSmiles("[H:1][H:2]", PS)
    gr = from_rdkit(m)
    if gr:
        t = element_tally(gr)
        if t.get("H") == 2:
            ok("两个 H 原子 → H:2")
        else:
            report("严重", "S12 H 原子计数错", str(t))

    # H 原子 + 隐式 H 混合
    m = Chem.MolFromSmiles("[H:1][C:2]([H])([H])[H]", PS)
    gr = from_rdkit(m)
    if gr:
        t = element_tally(gr)
        n_explicit = sum(1 for a in gr.atoms.values() if a.elem == "H")
        n_implicit = sum(a.n_h for a in gr.atoms.values() if a.elem != "H")
        expected = n_explicit + n_implicit
        if t.get("H") == expected:
            ok(f"H 总数 = 显式{n_explicit} + 隐式{int(n_implicit)} = {expected}")
        else:
            report("严重", "S12 H 总数错", f"tally={t.get('H')} expected={expected}")


def s13_key_stability():
    print("\n=== S13. #idx key 的稳定性 ===")
    # 同一分子，不同 SMILES 写法，无 map 原子的 key 会不同
    a = g("CCO")
    b = g("OCC")
    if a and b:
        same_sig = a.signature() == b.signature()
        print(f"  'CCO' vs 'OCC' signature 相同: {same_sig}")
        if not same_sig:
            report("中", "S13 同一分子的不同写法 signature 不同",
                   "无 map 原子用 #idx 作键，导致顺序敏感")
        else:
            ok("同一分子不同写法 signature 一致")


def s14_duplicate_bond_changes():
    print("\n=== S14. apply 遇重复 bond_changes ===")
    r = g("[CH3:1][CH2:2][OH:3]")
    if r is None:
        return
    # 同一根键给两个不同的新键级
    d = Delta(bond_changes=[("m1", "m2", 2), ("m1", "m2", 1)])
    out, prob = apply_checked(r, d)
    if out is None:
        ok(f"重复且矛盾的 bond_changes 被拒: {prob[0][:40]}")
    else:
        val = out.bonds.get(("m1", "m2"))
        report("中", "S14 重复 bond_changes 被静默接受",
               f"最终键级={val}（后写覆盖，上游 bug 被掩盖）")

    # 重复但一致
    d2 = Delta(bond_changes=[("m1", "m2", 2), ("m1", "m2", 2)])
    out2, p2 = apply_checked(r, d2)
    if out2 is not None:
        print(f"  重复但一致：接受（键级={out2.bonds.get(('m1','m2'))}），"
              f"行为可接受")


def s15_full_mapping_start():
    print("\n=== S15. _ensure_full_mapping 的 start 边界 ===")
    m = Chem.MolFromSmiles("CC", PS)
    # start 比现有 map 小
    try:
        out = _ensure_full_mapping(m, start=1)
        maps = [a.GetAtomMapNum() for a in out.GetAtoms()]
        if len(maps) == len(set(maps)):
            ok(f"start=1 无冲突，maps={maps}")
        else:
            report("严重", "S15 补号产生重复", str(maps))
    except Exception as e:
        report("中", "S15 补号崩溃", str(e))

    # 负 start
    try:
        out = _ensure_full_mapping(m, start=-5)
        maps = [a.GetAtomMapNum() for a in out.GetAtoms()]
        if any(x <= 0 for x in maps):
            report("中", "S15 负号被生成", str(maps))
        else:
            ok(f"负 start 被兜住，maps={maps}")
    except Exception as e:
        print(f"  负 start 抛异常（可接受）: {type(e).__name__}")


def s16_performance():
    print("\n=== S16. 性能：大分子会不会爆炸 ===")
    # 造一个大分子：40 个碳的链
    smi = "C" * 40
    m = Chem.MolFromSmiles(smi, PS)
    if m is None:
        print("  构造失败")
        return
    t0 = time.time()
    gr = from_rdkit(m)
    t1 = time.time()
    if gr is None:
        print("  from_rdkit 失败")
        return
    sig = gr.signature()
    t2 = time.time()
    # apply/diff
    gr2 = gr.copy()
    gr2.bonds[("m1", "m2")] = 2 if ("m1", "m2") in gr2.bonds else 1
    t3 = time.time()
    print(f"  40 原子链：from_rdkit {1000*(t1-t0):.1f}ms, "
          f"signature {1000*(t2-t1):.1f}ms")
    if (t1 - t0) > 1.0 or (t2 - t1) > 0.5:
        report("中", "S16 单次操作过慢", f"from_rdkit {t1-t0:.2f}s")
    else:
        ok(f"性能可接受（from_rdkit {1000*(t1-t0):.0f}ms, "
           f"signature {1000*(t2-t1):.0f}ms）")

    # 检查 signature 是否 O(n) 还是 O(n²)
    for n in (10, 20, 40):
        m2 = Chem.MolFromSmiles("C" * n, PS)
        if m2 is None:
            continue
        g2 = from_rdkit(m2)
        if g2 is None:
            continue
        t = time.time()
        for _ in range(20):
            g2.signature()
        dt = (time.time() - t) / 20
        print(f"    {n:>3} 原子: signature {1000*dt:.3f}ms")


def s17_graph_equality():
    print("\n=== S17. signature 是否足以判等 ===")
    # 同构但原子 key 顺序不同的图
    a = Graph({"a": Atom("C", 0, 0, 3, 0), "b": Atom("C", 0, 0, 3, 0)},
              {("a", "b"): 1})
    b = Graph({"b": Atom("C", 0, 0, 3, 0), "a": Atom("C", 0, 0, 3, 0)},
              {("b", "a"): 1})
    if a.signature() == b.signature():
        ok("插入顺序不同但 signature 一致")
    else:
        report("中", "S17 signature 对插入顺序敏感", "")

    # canonical() 是否幂等
    c = a.canonical()
    if c.signature() == c.canonical().signature():
        ok("canonical 幂等")
    else:
        report("中", "S17 canonical 不幂等", "")


def s18_radical_charge():
    print("\n=== S18. 自由基 + 电荷同时存在 ===")
    # 自由基阴离子
    cases = [
        ("自由基阴离子", "[CH2-:1]"),
        ("自由基阳离子", "[CH2+:1]"),
        ("氮氧自由基", "[O:1][N:2]"),
    ]
    for name, smi in cases:
        m = Chem.MolFromSmiles(smi, PS)
        if m is None:
            print(f"  {name}: 解析失败")
            continue
        gr = from_rdkit(m)
        if gr is None:
            print(f"  {name}: from_rdkit 失败（可能不合法）")
            continue
        back = to_rdkit(gr)
        if back is None:
            report("中", f"S18 {name} 往返失败", "")
            continue
        s1, s2 = Chem.MolToSmiles(m), Chem.MolToSmiles(back)
        rad1 = sum(a.GetNumRadicalElectrons() for a in m.GetAtoms())
        rad2 = sum(a.GetNumRadicalElectrons() for a in back.GetAtoms())
        chg1 = sum(a.GetFormalCharge() for a in m.GetAtoms())
        chg2 = sum(a.GetFormalCharge() for a in back.GetAtoms())
        if s1 == s2 and rad1 == rad2 and chg1 == chg2:
            ok(f"{name} 往返一致 ({s1})")
        else:
            report("中", f"S18 {name} 往返丢失信息",
                   f"{s1}→{s2}, rad {rad1}→{rad2}, chg {chg1}→{chg2}")


def main():
    print("=" * 74)
    print("P0/P1 对抗性审计 v2")
    print("=" * 74)

    for fn in (s11_verify_fixes, s12_element_tally, s13_key_stability,
               s14_duplicate_bond_changes, s15_full_mapping_start,
               s16_performance, s17_graph_equality, s18_radical_charge):
        try:
            fn()
        except Exception as e:
            report("严重", f"{fn.__name__} 自身崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 74)
    print(f"{PASS} 项通过，发现 {len(FOUND)} 个隐患")
    print("=" * 74)
    for sev, name, detail in FOUND:
        print(f"  [{sev}] {name}")
        if detail:
            print(f"        {detail}")
    return 0 if not [x for x in FOUND if x[0] == "严重"] else 1


if __name__ == "__main__":
    sys.exit(main())
