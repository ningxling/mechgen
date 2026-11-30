# -*- coding: utf-8 -*-
"""阶段 3+4 对抗性审计：Kekulé 归一化 + 桥接步。

## 背景

- `ring_kekule` 断裂（约 1.7%）是同一芳香环的不同 Kekulé 写法 → 归一化
- 其余断裂（`bond_and_atom` 32%、`h_shift` 19% 等）是真实变化 → 桥接步补
- 桥接步的两端都是 FlowER 真实分子，**不创造新分子**

## 这轮查什么

B1. Kekulé 归一化不改变化学（signature 不变）
B2. Kekulé 归一化能消除同一环的不同写法
B3. 桥接步后链完全连续
B4. 桥接步不引入新分子（元素/原子集合来自两端）
B5. 无法桥接时正确截断（不产出半成品）
B6. 特殊块仍判 special_block
B7. 统计数字准确
B8. 幂等/确定性
"""
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import _g
from mechgen.p2.build_final import build, build_chain
from mechgen.p2.io import ChainWriter, read_split
from mechgen.p2 import make_record
from mechgen.p2.schema import expect_of, record_to_parts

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
    return _g(smi)


# ---------------------------------------------------------------------------
def b1_resonance_detection():
    """B1: 共振式等价判定（取代已证伪的 Kekulé 归一化测试）。

    ★ 背景（2026-11-30）：我原以为需要 Kekulé 归一化，用户指出苯环
      Kekulé 只有 2 种；复查确认 RDKit 的 Kekulize 本来就稳定
      （我最初按键索引比较键级列表，不可比）。
      真正的问题是**共振式表示不一致**：电荷在环内迁移 + 环内键级重排。
      用户决定：这类当连续，不计 Δ。
    """
    print("\n=== B1. 共振式等价判定 ===")

    # 苯酚两种写法：应判为等价（同一分子）
    a = g("c1ccccc1O")
    b = g("Oc1ccccc1")
    if a is None or b is None:
        bad("中", "B1 构造失败", "")
        return
    if a.signature() == b.signature():
        ok("同一分子不同写法 signature 相同（RDKit Kekulize 稳定）")
    else:
        bad("中", "B1 同一分子 signature 不同", "")

    # 构造一个环内共振式：吡啶环上电荷位置互换
    #   N 上的负电荷 ↔ C 上的负电荷，环内双键重排
    forms = [
        ("c1cc[n-]cc1", None),
        ("c1cc[nH]cc1", None),
    ]
    # 用真实的共振式对：C1=CC=[N-]C=C1 与 [C-]1=CC=NC=C1
    x = g("C1=CC=[N-]C=C1")
    y = g("[C-]1=CC=NC=C1")
    if x is not None and y is not None:
        is_res, why = C.resonance_equivalent(x, y)
        if is_res:
            ok(f"环内电荷/键级重排判为共振式（{why}）")
        else:
            bad("中", "B1 真共振式未被识别", why)
    else:
        print("    （构造失败，跳过）")

    # 反例：有键增删的真实反应不该判为共振
    r1 = g("[NH4+:1].[OH-:2]")
    p1 = g("[NH3:1].[OH2:2]")
    if r1 is not None and p1 is not None:
        is_res, why = C.resonance_equivalent(r1, p1)
        if not is_res:
            ok(f"真实反应不判为共振（{why}）")
        else:
            bad("严重", "B1 真实反应被误判为共振", why)

    # 反例：原子集合不同
    r2 = g("[CH4:1]")
    if r1 is not None and r2 is not None:
        is_res, why = C.resonance_equivalent(r1, r2)
        if not is_res:
            ok(f"原子集合不同不判为共振（{why}）")
        else:
            bad("严重", "B1 原子集合不同却判为共振", why)


def b2_resonance_ring_only():
    """B2: 共振判定必须限定在环内（链上的互变异构不算）。"""
    print("\n=== B2. 共振判定限定在环内 ===")
    # 链状互变异构：C=C-O 与 C-C=O（不是环内）
    a = g("C=CO")
    b = g("CC=O")
    if a is None or b is None:
        bad("中", "B2 构造失败", "")
        return
    is_res, why = C.resonance_equivalent(a, b)
    if not is_res:
        ok(f"链上互变异构不判为共振（{why}）")
    else:
        bad("严重", "B2 链上互变异构被误判为共振", why)


def b3_bridge_makes_continuous():
    print("\n=== B3. 桥接后链完全连续 ===")
    # 造一条**可桥接**的不连续链：P1 与 R2 原子集合相同、只是质子位置不同。
    # （若两边原子集合都不同，桥接无法表达，会正确截断——那是 B5 的场景）
    r1 = g("[NH4+:1].[OH-:2]")
    p1 = g("[NH3:1].[OH2:2]")      # 质子从 N 到 O
    r2 = g("[NH4+:1].[OH-:2]")     # 又回到起点（原子集合相同）
    p2 = g("[NH3:1].[OH2:2]")
    if any(x is None for x in (r1, p1, r2, p2)):
        bad("中", "B3 构造失败", "")
        return

    g0, deltas, stat = build_chain([(r1, p1), (r2, p2)], normalize=False)
    if g0 is None:
        bad("严重", "B3 构建失败", "")
        return

    # 重放，检查每步都成功且连续性
    cur = g0
    n_ok = 0
    for (d, exp, kind) in deltas:
        nxt, probs = C.apply_checked(cur, d, strict_valence=False)
        if nxt is None:
            bad("严重", "B3 桥接后仍无法重放", str(probs))
            return
        if expect_of(nxt) != exp:
            bad("严重", "B3 expect 不匹配", kind)
            return
        n_ok += 1
        cur = nxt
    ok(f"重放 {n_ok} 步全成功（original {stat['original']}, bridge {stat['bridge']}）")

    if stat["bridge"] >= 1:
        ok(f"确实插入了 {stat['bridge']} 个桥接步")
    else:
        bad("中", "B3 没有插入桥接步", str(dict(stat)))

    # 最终状态应等于 p2
    if cur.signature() == p2.signature():
        ok("终点等于最后一步的产物")
    else:
        bad("严重", "B3 终点不等于目标", "")


def b4_bridge_no_new_molecules():
    print("\n=== B4. 桥接不引入新分子 ===")
    # 桥接步的两端来自 Flpwer 真实分子，所以元素必须守恒
    r1 = g("[NH4+:1].[OH-:2]")
    p1 = g("[NH3:1].[OH2:2]")
    r2 = g("[NH4+:1].[OH-:2]")     # 回到起点
    p2 = g("[NH3:1].[OH2:2]")
    if any(x is None for x in (r1, p1, r2, p2)):
        bad("中", "B4 构造失败", "")
        return

    g0, deltas, stat = build_chain([(r1, p1), (r2, p2)], normalize=False)
    if g0 is None:
        bad("严重", "B4 构建失败", "")
        return

    cur = g0
    for i, (d, exp, kind) in enumerate(deltas):
        nxt, _ = C.apply_checked(cur, d, strict_valence=False)
        if nxt is None:
            bad("严重", f"B4 第{i}步失败", kind)
            return
        # 每步元素守恒
        if C.element_tally(cur) != C.element_tally(nxt):
            bad("严重", f"B4 第{i}步元素不守恒", kind)
            return
        cur = nxt
    ok("每个桥接步元素守恒（不引入新原子）")


def b5_truncation():
    print("\n=== B5. 无法桥接时正确截断 ===")
    # 造一个"原子集合完全不同"的断裂：桥接无法表达
    r1 = g("[NH4+:1].[OH-:2]")
    p1 = g("[NH3:1].[OH2:2]")
    # 用**全新的 map 号**表示「完全不同的分子」——
    # 若复用 m1 会变成「N 变 C」，触发 ElementMismatchError，
    # 那是另一类问题（map 号冲突），不是这里要测的「原子集合不同」
    r2 = g("[CH4:3]")
    p2 = g("[CH3:3]")
    if any(x is None for x in (r1, p1, r2, p2)):
        bad("中", "B5 构造失败", "")
        return

    g0, deltas, stat = build_chain([(r1, p1), (r2, p2)], normalize=False)
    if g0 is None:
        bad("中", "B5 返回 None", "应为保留可用前缀")
        return
    # 应该截断在第一对之后
    if stat.get("bridge_fail") or stat.get("truncated_at_bridge"):
        ok(f"无法桥接被识别（stat={dict(stat)}）")
    else:
        bad("中", "B5 无法桥接却没标记", str(dict(stat)))

    # 保留的步必须可重放
    cur = g0
    for (d, exp, kind) in deltas:
        nxt, _ = C.apply_checked(cur, d, strict_valence=False)
        if nxt is None:
            bad("严重", "B5 截断后仍产出不可重放的步", kind)
            return
        cur = nxt
    ok(f"截断后保留的 {len(deltas)} 步都可重放")


def b6_special_block():
    print("\n=== B6. 特殊块仍正确处理 ===")
    # build_chain 不处理特殊块（由 build 处理），这里验证 build 的行为需要真实数据
    # 先用构造记录验证 schema
    rec = make_record("t:1", "special_block", None, [],
                      {"source_file": "t", "source_line": 1, "h_added": 0,
                       "normalized": [], "source_chain_num": "PC"},
                      {"split": "train", "heavy_atoms": 0, "fingerprint": ""})
    from mechgen.p2.schema import validate_record
    if not validate_record(rec):
        ok("special_block 记录格式合法")
    else:
        bad("中", "B6 special_block 记录非法", str(validate_record(rec)))


def b7_stats_accuracy():
    print("\n=== B7. 统计准确性 ===")
    with tempfile.TemporaryDirectory() as tmp:
        st = build(split="val", out_dir=Path(tmp) / "out",
                   verbose=False, normalize=True)
        recs = list(read_split(Path(tmp) / "out", "val"))
        n_orig = sum(1 for r in recs for d in (r.get("deltas") or [])
                     if d.get("kind") == "original")
        n_br = sum(1 for r in recs for d in (r.get("deltas") or [])
                   if d.get("kind") == "bridge")
        if n_orig == st["original_steps"]:
            ok(f"original 步数一致（{n_orig:,}）")
        else:
            bad("严重", "B7 original 步数不符",
                f"{n_orig} vs {st['original_steps']}")
        if n_br == st["bridge_steps"]:
            ok(f"bridge 步数一致（{n_br:,}）")
        else:
            bad("严重", "B7 bridge 步数不符",
                f"{n_br} vs {st['bridge_steps']}")
        total = sum(len(r.get("deltas") or []) for r in recs)
        if total == st["steps"]:
            ok(f"总步数一致（{total:,}）")
        else:
            bad("严重", "B7 总步数不符", f"{total} vs {st['steps']}")
        if n_orig + n_br == total:
            ok("original + bridge == 总步数")
        else:
            bad("中", "B7 kind 分类有遗漏", "")


def b8_deterministic():
    print("\n=== B8. 确定性 ===")
    r1 = g("[NH4+:1].[OH-:2]")
    p1 = g("[NH3:1].[OH2:2]")
    if r1 is None or p1 is None:
        return
    res = []
    for _ in range(3):
        g0, deltas, stat = build_chain([(r1, p1)], normalize=True)
        if g0 is None:
            bad("中", "B8 构建失败", "")
            return
        res.append((g0.signature(),
                    tuple((d.size(), exp, kind) for (d, exp, kind) in deltas)))
    if len(set(res)) == 1:
        ok("三次构建结果完全一致")
    else:
        bad("中", "B8 构建不确定", f"{len(set(res))} 种结果")


def main():
    print("=" * 76)
    print("阶段 3+4 对抗性审计：Kekulé 归一化 + 桥接步")
    print("=" * 76)
    for fn in (b1_resonance_detection, b2_resonance_ring_only,
               b3_bridge_makes_continuous, b4_bridge_no_new_molecules,
               b5_truncation, b6_special_block, b7_stats_accuracy,
               b8_deterministic):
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
