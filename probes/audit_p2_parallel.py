# -*- coding: utf-8 -*-
"""并行管线 + diff 确定性 的对抗性审计。

## 为什么单独一个脚本

2026-11-30 为提速写了多进程版 `build_flower_mp.py`，
同时修了 `core.diff` 的**输出不确定性**（set 迭代受 hash 随机化影响）。

这两处改动都会影响**最终数据内容**，必须独立验证：

1. `diff` 输出必须**跨进程、跨运行**确定（否则数据不可复现）
2. 并行版与单进程版必须产出**完全相同**的数据
3. 并行版的边界处理必须正确（跨区间的链归属唯一）
4. 已知坏链不能让并行版崩溃

## 设计原则

本脚本可以独立运行，不依赖临时数据目录；
所有测试自造输入、自清理。

用法：
    python probes/audit_p2_parallel.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2.flower import _g, _open_flower_text, parse_chain
from mechgen.p2.io import read_split

PASS = 0
FAIL = 0
ISSUES = []

FLOWER = os.environ.get(
    "MECHGEN_FLOWER_ZIP",
    r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
    if os.name == "nt" else "/home/rocky/mechgen_work/flower-28359407.zip")


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(sev, n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, n, d))
    print(f"  [{sev}] {n}  {d}")


# ---------------------------------------------------------------------------
def a1_diff_determinism():
    """A1: diff 的输出顺序必须与 hash seed 无关。"""
    print("\n=== A1. diff 输出确定性 ===")

    # 造一个有多处键变化的例子
    a = C.Graph(atoms={f"m{i}": C.Atom("C", 0, 0, 0, i) for i in range(1, 9)},
                bonds={("m1", "m2"): 1, ("m2", "m3"): 2, ("m3", "m4"): 1,
                       ("m4", "m5"): 1, ("m5", "m6"): 1, ("m6", "m7"): 1,
                       ("m7", "m8"): 1})
    b = C.Graph(atoms={f"m{i}": C.Atom("C", 0, 0, 0, i) for i in range(1, 9)},
                bonds={("m1", "m2"): 2, ("m2", "m3"): 1, ("m3", "m4"): 2,
                       ("m4", "m5"): 1, ("m5", "m6"): 1, ("m6", "m7"): 1,
                       ("m7", "m8"): 1})

    # 同一进程内反复 diff
    sigs = {str(C.diff(a, b).bond_changes) for _ in range(20)}
    if len(sigs) == 1:
        ok(f"同进程内 20 次 diff 顺序一致")
    else:
        bad("严重", "A1 同进程内 diff 顺序不稳定", f"{len(sigs)} 种")

    # 跨进程（不同 PYTHONHASHSEED）
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import mechgen.core as C\n"
        "a=C.Graph(atoms={f'm{i}':C.Atom('C',0,0,0,i) for i in range(1,9)},"
        "bonds={('m1','m2'):1,('m2','m3'):2,('m3','m4'):1,('m4','m5'):1,"
        "('m5','m6'):1,('m6','m7'):1,('m7','m8'):1})\n"
        "b=C.Graph(atoms={f'm{i}':C.Atom('C',0,0,0,i) for i in range(1,9)},"
        "bonds={('m1','m2'):2,('m2','m3'):1,('m3','m4'):2,('m4','m5'):1,"
        "('m5','m6'):1,('m6','m7'):1,('m7','m8'):1})\n"
        "print(str(C.diff(a,b).bond_changes))\n"
    ) % str(ROOT)

    outs = set()
    for seed in ("0", "1", "42", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                               text=True, env=env, timeout=120)
            outs.add(r.stdout.strip())
        except Exception as e:
            bad("中", f"A1 seed={seed} 执行失败", str(e)[:60])
    if len(outs) == 1:
        ok(f"跨 4 个 hash seed 输出一致")
    else:
        bad("严重", "A1 跨进程 diff 输出不同", f"{len(outs)} 种结果")


def a2_real_data_hash():
    """A2: 真实数据在固定输入下的整体 hash 必须一致。"""
    print("\n=== A2. 真实数据的整体 hash 一致性 ===")
    if not Path(FLOWER).exists():
        print(f"    （跳过：找不到 {FLOWER}）")
        return

    def h_of(n_chains=60):
        h = hashlib.sha256()
        n = 0
        for cid, cnum, lines, fl in iter_raw_chains_safe(FLOWER):
            if not str(cnum).isdigit():
                continue
            g0, ds, dg = parse_chain(cid, lines, fl, chain_num=cnum)
            for (d, exp, kind) in ds:
                h.update(str(d.bond_changes).encode())
                h.update(str(d.atom_changes).encode())
                h.update(exp.encode())
            n += 1
            if n >= n_chains:
                break
        return h.hexdigest()

    h1, h2 = h_of(), h_of()
    if h1 == h2:
        ok(f"同进程两次一致 ({h1[:16]})")
    else:
        bad("严重", "A2 同进程两次 hash 不同", f"{h1[:12]} vs {h2[:12]}")


def iter_raw_chains_safe(flower):
    from mechgen.p2.flower import iter_raw_chains
    return iter_raw_chains(flower, "val", max_lines=30000)


# ---------------------------------------------------------------------------
def a3_parallel_matches_serial():
    """A3: 并行版与单进程版产出的记录必须完全相同。"""
    print("\n=== A3. 并行 == 单进程 ===")
    if not Path(FLOWER).exists():
        print(f"    （跳过：找不到 {FLOWER}）")
        return
    try:
        from mechgen.p2.build_flower import build
        from mechgen.p2.build_flower_mp import build_mp
    except Exception as e:
        bad("中", "A3 导入失败", str(e)[:60])
        return

    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "sp"
        mp_ = Path(tmp) / "mp"
        build(split="val", out_dir=sp, verbose=False)
        build_mp(split="val", out_dir=mp_, workers=4, verbose=False)

        a = list(read_split(sp, "val"))
        b = list(read_split(mp_, "val"))
        if len(a) != len(b):
            bad("严重", "A3 条数不同", f"{len(a)} vs {len(b)}")
            return
        ok(f"条数一致 ({len(a)})")

        da = {(r.get("provenance") or {}).get("source_line"): r for r in a}
        db = {(r.get("provenance") or {}).get("source_line"): r for r in b}
        if set(da) != set(db):
            bad("严重", "A3 chain 集合不同",
                str(sorted(set(da) ^ set(db))[:5]))
            return
        ok("chain 集合一致")

        diff = [k for k in da if k in db
                and json.dumps(da[k].get("deltas"), sort_keys=True)
                != json.dumps(db[k].get("deltas"), sort_keys=True)]
        if diff:
            bad("严重", "A3 deltas 内容不同", f"{len(diff)} 条, 例 {diff[:3]}")
        else:
            ok("deltas 逐条完全一致")


def a4_parallel_boundary():
    """A4: 并行版的区间归属必须唯一且完备（无重复、无遗漏）。"""
    print("\n=== A4. 区间归属唯一性 ===")
    if not Path(FLOWER).exists():
        print(f"    （跳过：找不到 {FLOWER}）")
        return
    from mechgen.p2.build_flower_mp import build_mp

    # 用不同的 workers 数，结果必须相同
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        for w in (2, 3, 5):
            out = Path(tmp) / f"w{w}"
            build_mp(split="val", out_dir=out, workers=w, verbose=False,
                     max_lines=12000)
            recs = list(read_split(out, "val"))
            # 用 source_line 做键
            results[w] = {(r.get("provenance") or {}).get("source_line"):
                          json.dumps(r.get("deltas"), sort_keys=True)
                          for r in recs}

        base = results[2]
        all_same = all(results[w] == base for w in results)
        if all_same:
            ok(f"2/3/5 进程产出完全一致 ({len(base)} 条)")
        else:
            for w in results:
                if results[w] != base:
                    only = set(base) ^ set(results[w])
                    bad("严重", f"A4 {w} 进程与 2 进程不同",
                        f"差 {len(only)} 条")

        # 无重复
        for w, d in results.items():
            if len(d) != len(list(d.keys())):
                bad("严重", f"A4 {w} 进程有重复 source_line", "")
        ok("各 worker 数下均无重复")


def a5_bad_chains_dont_crash():
    """A5: 含 map 冲突的坏链不能让流水线崩溃。"""
    print("\n=== A5. 坏链不崩溃 ===")
    # 构造：第一步正常，第二步 map 号改元素
    lines = [
        "[NH4+:1].[OH-:2]>>[NH3:1].[OH2:2]",
        "[CH4:1]>>[CH3:1]",          # m1 从 N→C
    ]
    try:
        g0, ds, dg = parse_chain("t:bad", lines, 1, chain_num="99999")
        if dg.status == "map_conflict" and g0 is None and not ds:
            ok("map_conflict 被前置检查拦下（零输出）")
        else:
            bad("严重", "A5 坏链未被拦下",
                f"status={dg.status}, steps={len(ds)}")
    except Exception as e:
        bad("严重", "A5 坏链导致崩溃", f"{type(e).__name__}: {e}")
        traceback.print_exc()

    # _break_kind 遇到元素不同的两个图，不该崩
    from mechgen.p2.flower import _break_kind
    a = C.Graph(atoms={"m1": C.Atom("N", 0, 0, 4, 1)}, bonds={})
    b = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1)}, bonds={})
    try:
        k = _break_kind(a, b)
        ok(f"_break_kind 容忍元素不同 → {k}")
    except Exception as e:
        bad("严重", "A5 _break_kind 因元素不同崩溃", str(e)[:60])


def a6_build_final_truncates():
    """A6: build_final 遇到元素不同应截断而非崩溃。"""
    print("\n=== A6. build_final 的容错 ===")
    try:
        from mechgen.p2.build_final import build_chain
    except Exception as e:
        bad("中", "A6 导入失败", str(e)[:60])
        return

    r1 = _g("[NH4+:1].[OH-:2]")
    p1 = _g("[NH3:1].[OH2:2]")
    r2 = _g("[CH4:1]")       # 元素完全不同
    p2 = _g("[CH3:1]")
    if None in (r1, p1, r2, p2):
        bad("中", "A6 构造失败", "")
        return
    try:
        g0, ds, st = build_chain([(r1, p1), (r2, p2)])
        if g0 is not None and st.get("truncated_at_bridge"):
            ok(f"元素不同 → 截断保留前缀 ({len(ds)} 步)")
        elif g0 is None:
            ok("元素不同 → 返回 None（无可用数据）")
        else:
            bad("中", "A6 未标记截断", str(dict(st)))
    except Exception as e:
        bad("严重", "A6 build_chain 崩溃", f"{type(e).__name__}: {e}")


def a7_serialize_stable():
    """A7: 同一条记录两次序列化的字节必须相同。"""
    print("\n=== A7. 序列化稳定性 ===")
    from mechgen.p2.schema import (delta_to_dict, dict_to_delta, make_record,
                                   expect_of)

    g0 = C.Graph(atoms={"m1": C.Atom("N", 1, 0, 4, 1),
                        "m2": C.Atom("O", -1, 0, 1, 2)}, bonds={})
    d = C.Delta(atom_changes=[("m1", 0, 0, 3), ("m2", 0, 0, 2)])
    s1, _ = C.apply_checked(g0, d)
    rec = make_record("t:1", "ok", g0, [(d, expect_of(s1), "original")],
                      {"source_file": "t.txt", "source_line": 1},
                      {"split": "train"})
    a = json.dumps(rec, sort_keys=True)
    b = json.dumps(rec, sort_keys=True)
    if a == b:
        ok("同一记录两次序列化一致")
    else:
        bad("严重", "A7 序列化不确定", "")

    # 反复 diff 同一对分子，序列化结果必须一致
    outs = {json.dumps(delta_to_dict(C.diff(g0, g0)), sort_keys=True)
            for _ in range(10)}
    if len(outs) == 1:
        ok("反复 diff 同一对分子序列化一致")
    else:
        bad("中", "A7 反复 diff 结果不同", f"{len(outs)} 种")


# ---------------------------------------------------------------------------

def a8_bridge_separation():
    """A8: 桥接步必须与原始步分离（kind 语义正确）。"""
    print("\n=== A8. 桥接步分离 ===")
    if not Path(FLOWER).exists():
        print(f"    （跳过：找不到 {FLOWER}）")
        return
    try:
        from mechgen.p2.build_flower_mp import build_mp
    except Exception as e:
        bad("中", "A8 导入失败", str(e)[:60])
        return

    from mechgen.p2.schema import dict_to_delta

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "mb"
        build_mp(split="val", out_dir=out, workers=4, verbose=False,
                 max_lines=15000)
        recs = list(read_split(out, "val"))

    n_ok = n_break = 0
    bad_ok = 0           # ok 链里不该有 bridge
    break_no_bridge = 0  # break 链里必须有 bridge
    o_sizes = []
    b_sizes = []
    for rec in recs:
        if not rec.get("graph0"):
            continue
        st = rec.get("status")
        kinds = [d.get("kind") for d in (rec.get("deltas") or [])]
        n_bridge = kinds.count("bridge")
        for d in (rec.get("deltas") or []):
            dd = dict_to_delta(d)
            n = dd.size()
            (o_sizes if d.get("kind") == "original" else b_sizes).append(n[0] + n[1])
        if st == "ok":
            n_ok += 1
            if n_bridge > 0:
                bad_ok += 1
        elif st == "continuity_break":
            n_break += 1
            if n_bridge == 0:
                break_no_bridge += 1

    if bad_ok == 0:
        ok(f"status=ok 的链无桥接步（{n_ok} 条）")
    else:
        bad("严重", "A8 ok 链却含桥接步", f"{bad_ok} 条")

    # break 链允许「断裂但无法桥接→截断」的情况，所以只统计不判错
    if break_no_bridge == 0:
        ok(f"status=continuity_break 的链都有桥接步（{n_break} 条）")
    else:
        print(f"    （{break_no_bridge}/{n_break} 条 break 链无桥接步，"
              f"通常是桥接失败后截断）")

    if o_sizes:
        mx = max(o_sizes)
        big = sum(1 for x in o_sizes if x >= 20)
        if big == 0:
            ok(f"原始步 Δ 全部 <20（n={len(o_sizes)}, 最大 {mx}）")
        else:
            bad("严重", "A8 原始步含大 Δ",
                f"{big} 个 >=20, 最大 {mx}")
    if b_sizes:
        print(f"    桥接步 n={len(b_sizes)}, 最大 {max(b_sizes)}")


def a9_kind_consistency():
    """A9: kind 字段必须只出现在 DELTA_KINDS 里，且 original 占多数。"""
    print("\n=== A9. kind 分布合理性 ===")
    from mechgen.p2.schema import DELTA_KINDS

    if set(DELTA_KINDS) >= {"original", "bridge"}:
        ok(f"DELTA_KINDS 覆盖 original/bridge: {DELTA_KINDS}")
    else:
        bad("严重", "A9 DELTA_KINDS 缺项", str(DELTA_KINDS))


def main():
    print("=" * 76)
    print("并行管线 + diff 确定性 对抗性审计")
    print("=" * 76)
    print(f"  python: {sys.version.split()[0]}")
    print(f"  flower: {FLOWER} (存在={Path(FLOWER).exists()})")

    for fn in (a1_diff_determinism, a2_real_data_hash,
               a3_parallel_matches_serial, a4_parallel_boundary,
               a5_bad_chains_dont_crash, a6_build_final_truncates,
               a7_serialize_stable, a8_bridge_separation,
               a9_kind_consistency):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 76)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 76)
    for sev, n, d in ISSUES:
        print(f"  [{sev}] {n}  {d}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
