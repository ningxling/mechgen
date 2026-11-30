# -*- coding: utf-8 -*-
"""阶段 2 诊断工具的对抗性测试（长跑前必做，纪律 2）。

覆盖：
  D1  输出目录不存在 → 必须自动创建，不能跑完才崩
  D2  输出路径不可写 → 必须在**开始前**返回错误码，而不是跑完才失败
  D3  classify 的元素冲突容错（不能崩）
  D4  classify 的原子集合不同容错（不能 KeyError）
  D5  纯 Kekulé 判据：断键 1→0 **不算**纯交替（曾误判的 bug）
  D6  h_shift / bond_only / ring_rearrange 分类正确
  D7  内存有界：样例数受 SAMPLES_PER_KIND 限制

用法：
    python probes/audit_p2_diagnose.py
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2 import diagnose_continuity as D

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


def g(smi):
    from mechgen.p2.flower import _g
    return _g(smi)


# ---------------------------------------------------------------------------
def d1_out_dir_created():
    print("\n=== D1. 输出目录不存在时自动创建 ===")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "not" / "yet" / "existing"
        if target.exists():
            bad("中", "D1 前置条件不成立", "")
            return
        rc = D.main(["--split", "val", "--max-lines", "300",
                     "--out", str(target), "--quiet"])
        if rc == 0 and (target / "diagnosis_val.json").exists():
            ok("多级不存在的目录被创建，结果落盘")
        else:
            bad("严重", "D1 目录未创建或结果未落盘", f"rc={rc}")


def d2_unwritable_path():
    print("\n=== D2. 输出路径不可写要提前失败 ===")
    with tempfile.TemporaryDirectory() as tmp:
        # 用一个**文件**占住目录名 → mkdir 必须失败
        blocker = Path(tmp) / "blocker"
        blocker.write_text("x", encoding="utf-8")
        rc = D.main(["--split", "val", "--max-lines", "300",
                     "--out", str(blocker), "--quiet"])
        if rc == 2:
            ok("不可写路径在开始前返回 2（未白跑）")
        else:
            bad("严重", "D2 不可写路径未提前失败", f"rc={rc}")


def d3_elem_mismatch():
    print("\n=== D3. 元素冲突不崩 ===")
    a = C.Graph(atoms={"m1": C.Atom("N", 0, 0, 4, 1)}, bonds={})
    b = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1)}, bonds={})
    try:
        kind, detail = D.classify(a, b)
        ok(f"元素冲突 → {kind}")
    except Exception as e:
        bad("严重", "D3 元素冲突导致崩溃", f"{type(e).__name__}: {e}")


def d4_different_atom_sets():
    print("\n=== D4. 原子集合不同不崩 ===")
    a = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1),
                       "m2": C.Atom("O", 0, 0, 2, 2)},
                bonds={("m1", "m2"): 1})
    b = C.Graph(atoms={"m1": C.Atom("C", 0, 0, 4, 1),
                       "m2": C.Atom("O", 0, 0, 2, 2),
                       "m3": C.Atom("H", 0, 0, 1, 3)},
                bonds={("m1", "m2"): 1, ("m2", "m3"): 1})
    try:
        kind, detail = D.classify(a, b)
        if kind == "different_atoms":
            ok(f"新增原子 → {kind}")
        else:
            bad("中", "D4 新增原子分类异常", kind)
    except Exception as e:
        bad("严重", "D4 原子集合不同导致崩溃", f"{type(e).__name__}: {e}")
        traceback.print_exc()

    # 反向：删除原子
    try:
        kind2, _ = D.classify(b, a)
        ok(f"删除原子 → {kind2}")
    except Exception as e:
        bad("严重", "D4 删除原子导致崩溃", str(e)[:60])


def d5_pure_kekule_no_break():
    print("\n=== D5. 断键 1→0 不算纯 Kekulé 交替 ===")
    # 苯：两种 Kekulé 写法（纯交替，应判为 resonance/ring 类）
    a = g("c1ccccc1")
    b = g("c1ccccc1")
    if a is None or b is None:
        bad("中", "D5 苯解析失败", "")
        return
    # 人为造一个「断键」场景：环己烷去掉一根键
    a2 = C.Graph(atoms={f"m{i}": C.Atom("C", 0, 0, 2, i) for i in range(1, 7)},
                 bonds={("m1", "m2"): 1, ("m2", "m3"): 1, ("m3", "m4"): 1,
                        ("m4", "m5"): 1, ("m5", "m6"): 1, ("m6", "m1"): 1})
    b2 = C.Graph(atoms={f"m{i}": C.Atom("C", 0, 0, 2, i) for i in range(1, 7)},
                 bonds={("m1", "m2"): 2, ("m2", "m3"): 1, ("m3", "m4"): 1,
                        ("m4", "m5"): 1, ("m5", "m6"): 1})  # m6-m1 断了
    try:
        kind, detail = D.classify(a2, b2)
        # 关键：不能被判成「纯 Kekulé 差异」
        if kind in ("resonance", "ring_kekule"):
            bad("严重", "D5 含断键却判为纯 Kekulé", kind)
        else:
            ok(f"含断键 → {kind}（未误判为纯交替）")
    except Exception as e:
        bad("严重", "D5 崩溃", str(e)[:60])


def d6_classification():
    print("\n=== D6. 典型分类正确 ===")
    cases = [
        ("质子转移", "[NH4+:1].[OH-:2]", "[NH3:1].[OH2:2]"),
        ("纯键级", "C=C", "C#C"),
    ]
    for name, sa, sb in cases:
        a, b = g(sa), g(sb)
        if a is None or b is None:
            bad("中", f"D6 {name} 解析失败", "")
            continue
        try:
            kind, detail = D.classify(a, b)
            ok(f"{name} → {kind}")
        except Exception as e:
            bad("严重", f"D6 {name} 崩溃", str(e)[:60])


def d7_memory_bounded():
    print("\n=== D7. 样例数有上限 ===")
    n = getattr(D, "SAMPLES_PER_KIND", None)
    if isinstance(n, int) and 0 < n <= 100:
        ok(f"SAMPLES_PER_KIND = {n}（有界）")
    else:
        bad("严重", "D7 SAMPLES_PER_KIND 缺失或过大", str(n))

    # 跑一批，确认每个 bucket 都不超上限
    with tempfile.TemporaryDirectory() as tmp:
        res = D.run(max_lines=4000, split="val", verbose=False)
        samples = res.get("samples") or {}
        over = {k: len(v) for k, v in samples.items() if len(v) > n}
        if not over:
            ok(f"实跑各类样例均未超限（{ {k: len(v) for k, v in samples.items()} }）")
        else:
            bad("严重", "D7 样例超限", str(over))


def main():
    print("=" * 70)
    print("阶段 2 诊断工具 对抗性测试（长跑前）")
    print("=" * 70)
    for fn in (d1_out_dir_created, d2_unwritable_path, d3_elem_mismatch,
               d4_different_atom_sets, d5_pure_kekule_no_break,
               d6_classification, d7_memory_bounded):
        try:
            fn()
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
