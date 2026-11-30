# -*- coding: utf-8 -*-
"""P0/P1 第四轮审计：校验逻辑自身 + 表示完整性。

## 这轮与前几轮的区别

前三轮：查「语义对不对」「校验会不会被绕过」。
这轮：查 **「表示本身是否丢了信息」** 和 **「校验的比较方法是否成立」**。

## 第四轮发现并已修（2026-11-29）

| # | 严重度 | 隐患 | 后果 |
|---|---|---|---|
| R1 | **严重** | `apply_checked` 用**描述字符串**判定「新增违规」 | 同一原子原本违规、Δ 改了它的电荷后描述变了 → 被判为新增 → **误杀合法 Δ** |
| R2 | **严重** | 立体化学完全丢失 | `[C@H](F)(Cl)Br` 往返后手性中心消失；350 benchmark 有 30% 带立体化学，评测会误判 |
| R3 | 中 | 同位素丢失 | `[13CH4]` 与 `[CH4]` signature 相同 |
| R4 | 中 | `canonical()` 漏传 `stereo_atoms` | 顺反信息在规范化时被丢弃 |
| R5 | 中 | `Atom` 重建时写死字段 | `apply` 改电荷会把 isotope/chiral 静默清掉 |

## R2 的细节（最费劲的一个）

RDKit 输出 SMILES 斜线（`/`、`\`）的条件比想象的苛刻，踩了三次：

1. 只设 `bond.SetStereo(STEREOE)` → 不输出斜线
2. 加上 `SetStereoAtoms` → 仍不输出
3. 发现真正起作用的是**相邻单键的 `BondDir`**
4. 但 `BondDir` 是**有向**的，`AddBond` 的 begin/end 反了 → E/Z 变反
5. 最后发现必须在 `SanitizeMol` **之后**设 `BondDir`，之前设会被清掉

最终方案：保存有向的 `bond_dirs`，加键时按该方向加，Sanitize 后再设。
"""
import sys
import traceback

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          check_valence, diff, element_tally, from_rdkit,
                          graph_smiles, to_rdkit, valence_violation_keys)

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


def rt(smi):
    """往返：SMILES → Graph → SMILES"""
    m = Chem.MolFromSmiles(smi, PS)
    if m is None:
        return None, None
    gr = from_rdkit(m)
    if gr is None:
        return None, None
    back = to_rdkit(gr)
    return Chem.MolToSmiles(m), (Chem.MolToSmiles(back) if back else None)


# ---------------------------------------------------------------------------
def r1_violation_by_key():
    """R1: 「新增违规」必须按原子 key 判定，不能按描述字符串。"""
    print("\n=== R1. 新增违规的判定方式 ===")

    # 构造：O 本来就违规（4 价），Δ 改它的电荷使描述变化
    gr = Graph(
        atoms={"m1": Atom("C", 0, 0, 3, 1),
               "m2": Atom("O", 0, 0, 3, 2),
               "m3": Atom("Na", 0, 0, 0, 3)},
        bonds={("m1", "m2"): 1},
    )
    before = check_valence(gr)
    if not before:
        bad("中", "R1 测试前提不成立", "输入应已违规")
        return
    print(f"    输入已有违规: {before}")

    # Δ: O 电荷 0→+1（描述变），Na 电荷 0→-1（平衡电荷）
    d = Delta(atom_changes=[("m2", 1, 0, 3), ("m3", -1, 0, 0)])
    out, prob = apply_checked(gr, d)
    if out is not None:
        ok("原有违规换了描述 → 不判为新增（原误杀已修）")
    else:
        bad("严重", "R1 仍在误杀", str(prob))

    # 反向：真正新增的违规必须拒
    gr2 = g("[CH3:1][OH:2]")
    if gr2 is None:
        return
    ks = sorted(gr2.atoms)
    d2 = Delta(atom_changes=[(ks[0], 0, 0, 5)])   # C 塞到 5H
    out2, p2 = apply_checked(gr2, d2)
    if out2 is None:
        ok("真正新增的违规仍被拒")
    else:
        bad("严重", "R1 新增违规未被拒", "")

    # valence_violation_keys 可用
    keys = valence_violation_keys(gr)
    if keys == {"m2"}:
        ok(f"valence_violation_keys 返回正确: {keys}")
    else:
        bad("中", "R1 valence_violation_keys 异常", str(keys))


def r2_stereo_atom():
    """R2: 手性中心（原子立体）。"""
    print("\n=== R2. 原子手性 ===")
    cases = [
        "[C@H:1]([F:2])([Cl:3])[Br:4]",
        "[C@@H:1]([F:2])([Cl:3])[Br:4]",
        "C1C[C@H]2CC1C2",
        "[C@H:1]([OH:2])([CH3:3])[CH2:4][CH3:5]",
    ]
    for smi in cases:
        s1, s2 = rt(smi)
        if s1 is None:
            bad("中", f"R2 {smi} 无法处理", "")
            continue
        if s1 == s2:
            ok(f"手性保留: {smi[:34]}")
        else:
            bad("严重", f"R2 手性丢失: {smi}", f"{s1} → {s2}")

    # (R) 与 (S) 必须签名不同
    a = g("[C@H:1]([F:2])([Cl:3])[Br:4]")
    b = g("[C@@H:1]([F:2])([Cl:3])[Br:4]")
    if a and b and a.signature() != b.signature():
        ok("(R) 与 (S) signature 不同")
    else:
        bad("严重", "R2 对映体 signature 相同", "")


def r3_stereo_bond():
    """R3: 键立体（顺反）。"""
    print("\n=== R3. 顺反异构 ===")
    cases = [
        "C/C=C/C", "C/C=C\\C",
        "C/C=C/C=C/C", "C/C=C/C=C\\C",
        "C/C=C(/C)CC",
        "C/C=C/C=C\\C=C/C",
    ]
    n_ok = 0
    for smi in cases:
        s1, s2 = rt(smi)
        if s1 is None:
            bad("中", f"R3 {smi} 无法处理", "")
            continue
        if s1 == s2:
            n_ok += 1
        else:
            bad("严重", f"R3 顺反丢失: {smi}", f"{s1} → {s2}")
    if n_ok == len(cases):
        ok(f"全部 {len(cases)} 个顺反用例往返一致")

    # 顺式与反式必须签名不同
    a = g("C/C=C/C")
    b = g("C/C=C\\C")
    if a and b and a.signature() != b.signature():
        ok("顺式与反式 signature 不同")
    else:
        bad("严重", "R3 顺反异构 signature 相同", "")


def r4_isotope():
    """R4: 同位素。"""
    print("\n=== R4. 同位素 ===")
    for smi in ["[13CH4:1]", "[2H:1][OH:2]", "[13C:1](=[O:2])[OH:3]"]:
        s1, s2 = rt(smi)
        if s1 is None:
            bad("中", f"R4 {smi} 无法处理", "")
            continue
        if s1 == s2:
            ok(f"同位素保留: {smi}")
        else:
            bad("中", f"R4 同位素丢失: {smi}", f"{s1} → {s2}")

    a = g("[13CH4:1]")
    b = g("[CH4:1]")
    if a and b and a.signature() != b.signature():
        ok("[13CH4] 与 [CH4] signature 不同")
    else:
        bad("严重", "R4 同位素签名相同", "会被判为同一状态")


def r5_atom_rebuild():
    """R5: apply 重建 Atom 时是否保留 isotope/chiral。"""
    print("\n=== R5. apply 是否保留 isotope/chiral ===")
    gr = g("[13C@H:1]([F:2])([Cl:3])[Br:4]")
    if gr is None:
        bad("中", "R5 测试分子构造失败", "")
        return
    ks = sorted(gr.atoms)
    # 只改一个无关原子的电荷？会破坏守恒。用空 Δ 验证不丢
    out, _ = apply_checked(gr, Delta(), strict_valence=False)
    if out is None:
        bad("中", "R5 空 Δ 被拒", "")
        return
    lost_iso = [k for k in gr.atoms if out.atoms[k].isotope != gr.atoms[k].isotope]
    lost_chi = [k for k in gr.atoms if out.atoms[k].chiral != gr.atoms[k].chiral]
    if not lost_iso and not lost_chi:
        ok("空 Δ 不丢 isotope/chiral")
    else:
        bad("严重", "R5 空 Δ 丢失字段",
            f"isotope={lost_iso}, chiral={lost_chi}")

    # 改一个原子的 n_h（会破坏守恒但用 apply 测机械性）
    first = ks[0]
    a0 = gr.atoms[first]
    d = Delta(atom_changes=[(first, a0.charge, a0.radicals, a0.n_h)])
    out2 = apply(gr, d)
    if out2 is not None:
        if (out2.atoms[first].isotope == a0.isotope and
                out2.atoms[first].chiral == a0.chiral):
            ok("apply 改原子时保留 isotope/chiral")
        else:
            bad("严重", "R5 apply 丢失字段", "")


def r6_canonical_fields():
    """R6: canonical() 是否传全所有字段。"""
    print("\n=== R6. canonical 是否丢字段 ===")
    gr = g("C/C=C/C")
    if gr is None:
        bad("中", "R6 测试分子构造失败", "")
        return
    c = gr.canonical()
    if (set(c.stereo_bonds) == set(gr.stereo_bonds) and
            set(c.stereo_atoms) == set(gr.stereo_atoms) and
            set(c.bond_dirs) == set(gr.bond_dirs)):
        ok("canonical 保留 stereo/bond_dirs")
    else:
        bad("严重", "R6 canonical 丢字段",
            f"stereo_bonds {len(gr.stereo_bonds)}→{len(c.stereo_bonds)}, "
            f"stereo_atoms {len(gr.stereo_atoms)}→{len(c.stereo_atoms)}, "
            f"bond_dirs {len(gr.bond_dirs)}→{len(c.bond_dirs)}")

    # canonical 幂等
    if c.signature() == c.canonical().signature():
        ok("canonical 幂等")
    else:
        bad("中", "R6 canonical 不幂等", "")


def r7_signature_isomer():
    """R7: signature 能否区分各种异构体。"""
    print("\n=== R7. signature 的异构体区分能力 ===")
    groups = [
        ("乙醇 vs 二甲醚", "CCO", "COC", True),
        ("(R) vs (S)", "[C@H](F)(Cl)Br", "[C@@H](F)(Cl)Br", True),
        ("顺 vs 反", "C/C=C/C", "C/C=C\\C", True),
        ("13C vs 12C", "[13CH4]", "[CH4]", True),
        ("乙醇 两种写法", "CCO", "OCC", False),
        ("丙酮 两种写法", "CC(=O)C", "CC(C)=O", False),
    ]
    for name, s1, s2, should_differ in groups:
        a, b = g(s1), g(s2)
        if a is None or b is None:
            bad("中", f"R7 用例构造失败: {name}", "")
            continue
        differ = a.signature() != b.signature()
        if differ == should_differ:
            ok(f"{name}: {'不同 ✓' if should_differ else '相同 ✓'}")
        else:
            bad("严重", f"R7 {name} 判定错误",
                f"期望{'不同' if should_differ else '相同'}，实际相反")


def main():
    print("=" * 74)
    print("P0/P1 第四轮审计：校验逻辑 + 表示完整性")
    print("=" * 74)

    for fn in (r1_violation_by_key, r2_stereo_atom, r3_stereo_bond,
               r4_isotope, r5_atom_rebuild, r6_canonical_fields,
               r7_signature_isomer):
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
