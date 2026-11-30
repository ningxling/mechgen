# -*- coding: utf-8 -*-
"""P0/P1 第五轮审计：真实数据规模 + 字段一致性。

## 这轮与前几轮的区别

前四轮：查语义、查校验绕过、查表示丢信息。
这轮：查 **「规模下的稳定性」** 和 **「字段在各操作间是否一致」**。

前几轮反复出现同一类 bug（改了字段但某个操作忘了同步），
这轮系统性地扫一遍「所有会重建 Graph 的地方」。

## 第五轮发现并已修（2026-11-29）

| # | 严重度 | 隐患 | 后果 |
|---|---|---|---|
| V1 | **严重** | `Graph.copy()` 只复制 atoms/bonds | `apply()` 第一步就是 copy → **每步都丢失立体信息** |
| V2 | 中 | 删原子只清 bonds | stereo_bonds / bond_dirs 留幽灵键 |
| V3 | 中 | 重复 `atom_changes` 静默覆盖 | 上游构造 Δ 的 bug 被掩盖 |
| V4 | 中 | 浮点字段被接受 | `charge=0.5` 通过全部检查，电荷守恒比较不可靠 |
| V5 | 低 | 空/空白原子 key 被接受 | `materialize_h` 会造出 `.h0` 这类歧义名 |
"""
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          check_atom_fields, diff, from_rdkit, to_rdkit)

PS = Chem.SmilesParserParams()
PS.removeHs = False

PASS = 0
FAIL = 0
ISSUES = []


def ok(name):
    global PASS
    PASS += 1
    print(f"  [OK] {name}")


def bad(sev, name, detail=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, name, detail))
    print(f"  [{sev}] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def v1_copy_fields():
    """V1: copy() 必须保留所有字段。"""
    print("\n=== V1. copy() 字段完整性 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        bad("中", "V1 测试分子构造失败", "")
        return
    c = gr.copy()
    checks = [
        ("atoms", set(c.atoms) == set(gr.atoms)),
        ("bonds", c.bonds == gr.bonds),
        ("stereo_bonds", c.stereo_bonds == gr.stereo_bonds),
        ("stereo_atoms", c.stereo_atoms == gr.stereo_atoms),
        ("bond_dirs", c.bond_dirs == gr.bond_dirs),
    ]
    for name, good in checks:
        if good:
            ok(f"copy 保留 {name}")
        else:
            bad("严重", f"V1 copy 丢失 {name}", "")

    # 深拷贝性：改副本不影响原图
    c.atoms["new"] = Atom("C", 0, 0, 4, 99)
    if "new" not in gr.atoms:
        ok("copy 是独立对象（改副本不影响原图）")
    else:
        bad("严重", "V1 copy 与原件共享 atoms", "")


def v2_apply_preserves():
    """V2: apply 之后立体信息必须保留。"""
    print("\n=== V2. apply 是否保留立体信息 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    out = apply(gr, Delta())
    if out is None:
        bad("中", "V2 空 Δ 被拒", "")
        return
    if out.bond_dirs == gr.bond_dirs and out.stereo_bonds == gr.stereo_bonds:
        ok("apply 空 Δ 保留 bond_dirs/stereo_bonds")
    else:
        bad("严重", "V2 apply 丢失立体", "")

    # 转 SMILES 验证
    m = to_rdkit(out)
    if m is not None:
        s = Chem.MolToSmiles(m)
        if "/" in s or "\\" in s:
            ok(f"apply 后 SMILES 仍带斜线: {s}")
        else:
            bad("严重", "V2 apply 后斜线丢失", s)


def v3_remove_atom_cleanup():
    """V3: 删原子必须清理所有相关记录。"""
    print("\n=== V3. 删原子是否清理幽灵键 ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    ks = sorted(gr.atoms)
    victim = ks[-1]          # 删最后一个原子
    d = Delta(removed_atoms=[victim])
    out = apply(gr, d)
    if out is None:
        bad("中", "V3 删原子失败", "")
        return
    ghosts = {
        "bonds": [p for p in out.bonds if victim in p],
        "stereo_bonds": [p for p in out.stereo_bonds if victim in p],
        "stereo_atoms": [p for p in out.stereo_atoms if victim in p],
        "bond_dirs": [p for p in out.bond_dirs if victim in p],
    }
    clean = all(not v for v in ghosts.values())
    if clean:
        ok("删原子后无幽灵键（四个 dict 都清理了）")
    else:
        bad("中", "V3 存在幽灵键", str({k: v for k, v in ghosts.items() if v}))


def v4_duplicate_changes():
    """V4: 重复的 atom_changes 必须被拒。"""
    print("\n=== V4. 重复 atom_changes ===")
    r = g("[CH3:1][OH:2]")
    if r is None:
        return
    cases = [
        ("完全相同", [("m1", 0, 0, 3), ("m1", 0, 0, 3)]),
        ("冲突", [("m1", 0, 0, 3), ("m1", 1, 0, 3)]),
        ("顺序反", [("m1", 1, 0, 3), ("m1", 0, 0, 3)]),
    ]
    for desc, ch in cases:
        out, p = apply_checked(r, Delta(atom_changes=ch), strict_valence=False)
        if out is None:
            ok(f"重复（{desc}）被拒")
        else:
            bad("中", f"V4 重复 atom_changes（{desc}）被接受",
                f"最终电荷={out.atoms['m1'].charge}")


def v5_field_types():
    """V5: 字段类型必须正确。"""
    print("\n=== V5. 字段类型校验 ===")
    cases = [
        ("charge 浮点", Graph(atoms={"m1": Atom("C", 0.5, 0, 4, 1)}, bonds={})),
        ("radicals 浮点", Graph(atoms={"m1": Atom("C", 0, 1.5, 3, 1)}, bonds={})),
        ("n_h 浮点", Graph(atoms={"m1": Atom("C", 0, 0, 3.5, 1)}, bonds={})),
        ("正常整数", Graph(atoms={"m1": Atom("C", 0, 0, 4, 1)}, bonds={})),
    ]
    for desc, gr in cases:
        fields = check_atom_fields(gr)
        out, p = apply_checked(gr, Delta())
        if desc == "正常整数":
            if out is not None:
                ok(f"{desc} 通过")
            else:
                bad("中", f"V5 {desc} 被误拒", str(p))
        else:
            if out is None:
                ok(f"{desc} 被拒")
            else:
                bad("中", f"V5 {desc} 被接受", "")


def v6_empty_key():
    """V6: 空 key 必须被拒。"""
    print("\n=== V6. 原子 key 合法性 ===")
    for key in ["", " ", "\t"]:
        gr = Graph(atoms={key: Atom("C", 0, 0, 4, 1)}, bonds={})
        out, p = apply_checked(gr, Delta())
        if out is None:
            ok(f"key={key!r} 被拒")
        else:
            bad("低", f"V6 key={key!r} 被接受", "")

    # 正常 key 通过
    gr = Graph(atoms={"m1": Atom("C", 0, 0, 4, 1)}, bonds={})
    out, _ = apply_checked(gr, Delta())
    if out is not None:
        ok("正常 key 通过")


def v7_consistency_after_ops():
    """V7: 连续操作后 signature 是否仍与重建的一致。"""
    print("\n=== V7. 连续操作的一致性 ===")
    # 同一个分子，用两种路径得到同一状态，signature 应相同
    a = g("C/C=C/C[OH:1]")
    if a is None:
        return
    b = a.copy()
    b2 = a.copy()
    # 路径1：空 Δ
    p1 = apply(a, Delta())
    # 路径2：先 copy 再空 Δ
    p2 = apply(b, Delta())
    if p1 and p2 and p1.signature() == p2.signature():
        ok("同一图经不同路径得到相同 signature")
    else:
        bad("中", "V7 路径依赖", "")

    # canonical 之后 signature 不变
    if p1 and p1.signature() == p1.canonical().signature():
        ok("canonical 不改变 signature")
    else:
        bad("中", "V7 canonical 改变了 signature", "")


def v8_stereo_roundtrip_through_apply():
    """V8: 立体信息经过多次 apply 后仍能正确输出。"""
    print("\n=== V8. 立体信息经多次 apply ===")
    gr = g("C/C=C/C[OH:1]")
    if gr is None:
        return
    cur = gr
    for i in range(5):
        nxt = apply(cur, Delta())
        if nxt is None:
            bad("中", f"V8 第 {i+1} 次 apply 失败", "")
            return
        cur = nxt
    m = to_rdkit(cur)
    s = Chem.MolToSmiles(m) if m else None
    if s and ("/" in s or "\\" in s):
        ok(f"5 次 apply 后仍带斜线: {s}")
    else:
        bad("严重", "V8 多次 apply 后斜线丢失", str(s))


def main():
    print("=" * 74)
    print("P0/P1 第五轮审计：规模稳定性 + 字段一致性")
    print("=" * 74)

    for fn in (v1_copy_fields, v2_apply_preserves, v3_remove_atom_cleanup,
               v4_duplicate_changes, v5_field_types, v6_empty_key,
               v7_consistency_after_ops, v8_stereo_roundtrip_through_apply):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 74)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 74)
    for sev, name, detail in ISSUES:
        print(f"  [{sev}] {name}  {detail}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
