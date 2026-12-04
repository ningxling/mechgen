# -*- coding: utf-8 -*-
"""apply_checked 自检：状态转移的可信性。

这是搜索层真正依赖的算子。它必须满足：
  A. 合法 Δ → 精确得到目标（不多不少）
  B. 非法 Δ → **明确拒绝并给出原因**（不静默通过）
  C. 输入本来就有价态问题 → 不冤枉 Δ
  D. 拒绝时不返回半成品

运行：python mechgen/selftest_apply.py
"""
import sys
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mechgen.core import (Atom, Delta, Graph, apply, apply_checked,
                          check_valence, diff, element_tally, from_rdkit,
                          graph_smiles, total_charge)

PS = Chem.SmilesParserParams()
PS.removeHs = False

PASS = 0
FAIL = 0
ISSUES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}")
    else:
        FAIL += 1
        ISSUES.append(f"{name}  {detail}")
        print(f"  [FAIL] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return from_rdkit(m) if m is not None else None


def same(a, b):
    return a is not None and b is not None and a.signature() == b.signature()


# ---------------------------------------------------------------------------
def t_accept():
    print("\n=== A. 合法 Δ 必须通过且精确 ===")

    cases = [
        ("羟醛加成", "[OH-:1].[CH3:9][CH:2]=[O:3]",
         "[CH3:9][CH:2]([OH:1])[O-:3]"),
        ("质子转移", "[H:3][N+:1]([H:4])([H:5])[H:6].[N-:2]([H:7])[H:8]",
         "[N:1]([H:4])([H:5])[H:6].[N:2]([H:3])([H:7])[H:8]"),
        ("SN2 取代", "[OH-:1].[CH3:2][Cl:3]", "[CH3:2][OH:1].[Cl-:3]"),
        ("消除成烯", "[H:3][CH2:1][CH2:2][Br:4]", "[CH2:1]=[CH2:2].[H:3][Br:4]"),
        ("羧酸根共振", "[CH3:1][C:2](=[O:3])[O-:4]",
         "[CH3:1][C:2]([O-:3])=[O:4]"),
    ]
    for name, rs, ps in cases:
        r, p = g(rs), g(ps)
        if r is None or p is None:
            check(f"A {name}", False, "SMILES 解析失败")
            continue
        d = diff(r, p)
        out, problems = apply_checked(r, d)
        ok = out is not None and out.signature() == p.signature()
        check(f"A {name}（Δ 改 {d.size()[0]} 原 {d.size()[1]} 键）",
              ok, str(problems) if not ok else "")


def t_accept_nh():
    """n_h 变化的专项测试（2026-11-30 变异测试发现的数据盲区）。

    ★ 为什么单列一组：
      实测 PMechDB 全量 11,694 条里**没有一条改变 n_h**
      （隐式 H 在反应中不变），FlowER 又全是显式 H（n_h 恒为 0）。
      也就是说 n_h 字段**从未被真实数据验证过**——
      变异测试里「diff 漏掉 n_h」在这两个数据集上都是 100% 通过，
      证明它们的验证能力覆盖不到 n_h。

      所以必须用构造案例补上，否则 n_h 的实现错了也无人知晓。
    """
    print("\n=== A2. n_h 变化专项（真实数据未覆盖，必须构造）===")

    cases = [
        ("质子转移 NH4+ → NH3",
         "[NH4+:1].[OH-:2]", "[NH3:1].[OH2:2]",
         [("m1", 4, 3), ("m2", 1, 2)]),
        ("两性离子重排",
         "[NH3+:1][CH2-:2]", "[NH2:1][CH3:2]",
         [("m1", 3, 2), ("m2", 2, 3)]),
        ("铵→胺 + 醇→醇负",
         "[NH4+:1].[CH3:2][O-:3]", "[NH3:1].[CH3:2][OH:3]",
         [("m1", 4, 3), ("m3", 0, 1)]),
    ]
    for name, rs, ps, expect_changes in cases:
        r, p = g(rs), g(ps)
        if r is None or p is None:
            check(f"A2 {name}", False, "SMILES 解析失败")
            continue
        # 前置：必须元素与电荷都守恒，否则测的不是 n_h
        if element_tally(r) != element_tally(p):
            check(f"A2 {name}", False, "用例本身元素不守恒")
            continue
        if total_charge(r) != total_charge(p):
            check(f"A2 {name}", False, "用例本身电荷不守恒")
            continue

        d = diff(r, p)
        actual = [(k, r.atoms[k].n_h, nh) for (k, c, rad, nh) in d.atom_changes
                  if r.atoms[k].n_h != nh]
        # 1) Δ 必须真的记录了 n_h 变化
        if sorted(actual) != sorted(expect_changes):
            check(f"A2 {name} 的 Δ 记录了 n_h 变化", False,
                  f"期望 {expect_changes}，实际 {actual}")
            continue
        # 2) 重建必须精确
        out, problems = apply_checked(r, d)
        ok = out is not None and out.signature() == p.signature()
        check(f"A2 {name}（n_h 变化 {actual}）", ok,
              str(problems) if not ok else "")

    # 3) 关键的负向验证：把 n_h 变化抹掉后，必须重建失败
    r, p = g("[NH4+:1].[OH-:2]"), g("[NH3:1].[OH2:2]")
    if r is not None and p is not None:
        d = diff(r, p)
        # 抹掉 n_h（改成源值）→ 模拟「diff 漏掉 n_h」的 bug
        broken = Delta(
            atom_changes=[(k, c, rad, r.atoms[k].n_h if k in r.atoms else nh)
                          for (k, c, rad, nh) in d.atom_changes]
        )
        out_bad = apply(r, broken)
        differs = (out_bad is None or
                   out_bad.signature() != p.signature())
        check("A2 抹掉 n_h 后重建必然失败（证明测试有检验力）", differs,
              "抹掉 n_h 仍重建成功 → 测试无检验力")


def t_stereo_isotope():
    """立体与同位素的 Δ 表达（2026-11-30 第八轮审计后补）。

    ★ 为什么单列：
      原先 Delta 只有 charge/radicals/n_h 三个字段，
      手性翻转、顺反翻转、同位素标记的 Δ 全是**空的**，
      即这些化学变化在表示层无法表达。
      实测 350 benchmark 有 30% 分子带立体化学。

    ★ 每组都配「抹掉字段必然失败」的负向验证，
      防止又变成一组恒真测试。
    """
    print("\n=== A3. 立体与同位素的 Δ 表达 ===")

    cases = [
        ("SN2 手性翻转",
         "[C@H:1]([F:2])([Cl:3])[Br:4]", "[C@@H:1]([F:2])([Cl:3])[Br:4]",
         "chiral"),
        ("顺反翻转（E→Z）",
         "C/C=C/C", "C/C=C\\C", "stereo"),
        ("同位素标记",
         "[CH4:1]", "[13CH4:1]", "isotope"),
        ("同位素去除",
         "[13CH4:1]", "[CH4:1]", "isotope"),
        ("手性 + 同位素同时变",
         "[13C@H:1]([F:2])([Cl:3])[Br:4]", "[13C@@H:1]([F:2])([Cl:3])[Br:4]",
         "chiral"),
    ]

    for name, rs, ps, kind in cases:
        r, p = g(rs), g(ps)
        if r is None or p is None:
            check(f"A3 {name}", False, "SMILES 解析失败")
            continue

        d = diff(r, p)
        # 1) Δ 必须非空（这是本轮修复的核心）
        if d.is_empty():
            check(f"A3 {name}: Δ 非空", False,
                  "Δ 为空 → 该变化无法表达")
            continue
        # 2) 对应字段必须真的被填充
        field_map = {
            "chiral": d.chiral_changes,
            "isotope": d.isotope_changes,
            "stereo": d.stereo_changes,
        }
        filled = field_map[kind]
        check(f"A3 {name}: Δ 记录了 {kind} 变化", bool(filled),
              f"{kind}_changes 为空")
        # 3) 重建必须精确
        out, problems = apply_checked(r, d, strict_valence=False)
        ok = out is not None and out.signature() == p.signature()
        check(f"A3 {name}: 重建精确", ok, str(problems) if not ok else "")

    # ---- 负向验证：抹掉对应字段后必须失败 ----
    print("    （负向：抹掉字段后应失败）")

    # 手性
    r, p = g("[C@H:1]([F:2])([Cl:3])[Br:4]"), g("[C@@H:1]([F:2])([Cl:3])[Br:4]")
    if r and p:
        d = diff(r, p)
        d2 = Delta(atom_changes=d.atom_changes, bond_changes=d.bond_changes,
                   added_atoms=d.added_atoms, removed_atoms=d.removed_atoms)
        out = apply(r, d2)
        check("A3 抹掉 chiral 后必然失败（有检验力）",
              out is None or out.signature() != p.signature(),
              "抹掉 chiral 仍重建成功 → 测试无检验力")

    # 顺反
    r, p = g("C/C=C/C"), g("C/C=C\\C")
    if r and p:
        d = diff(r, p)
        d2 = Delta(atom_changes=d.atom_changes, bond_changes=d.bond_changes,
                   added_atoms=d.added_atoms, removed_atoms=d.removed_atoms)
        out = apply(r, d2)
        check("A3 抹掉 stereo 后必然失败（有检验力）",
              out is None or out.signature() != p.signature(),
              "抹掉 stereo 仍重建成功 → 测试无检验力")

    # 同位素
    r, p = g("[CH4:1]"), g("[13CH4:1]")
    if r and p:
        d = diff(r, p)
        d2 = Delta(atom_changes=d.atom_changes, bond_changes=d.bond_changes,
                   added_atoms=d.added_atoms, removed_atoms=d.removed_atoms)
        out = apply(r, d2)
        check("A3 抹掉 isotope 后必然失败（有检验力）",
              out is None or out.signature() != p.signature(),
              "抹掉 isotope 仍重建成功 → 测试无检验力")


def t_reject():
    print("\n=== B. 非法 Δ 必须被拒绝且给出原因 ===")
    r = g("[CH3:1][CH2:2][OH:3]")

    # B1 引用不存在的原子
    d = Delta(atom_changes=[("m99", 0, 0, 0)])
    out, prob = apply_checked(r, d)
    check("B1 引用不存在原子被拒", out is None and prob, str(prob))

    # B2 非法键级
    d = Delta(bond_changes=[("m1", "m2", 1.5)])
    out, prob = apply_checked(r, d)
    check("B2 键级 1.5 被拒", out is None and prob, str(prob))

    # B3 造出五价碳（把 C1 的 H 改成 5）
    d = Delta(atom_changes=[("m1", 0, 0, 5)])
    out, prob = apply_checked(r, d)
    check("B3 五价碳被拒", out is None and prob, str(prob))

    # B4 删除原子 → 元素不守恒
    d = Delta(removed_atoms=["m1"])
    out, prob = apply_checked(r, d)
    check("B4 删原子被拒（元素不守恒）", out is None and prob, str(prob))

    # B5 电荷不守恒（凭空加 +1）
    d = Delta(atom_changes=[("m3", 1, 0, 1)])
    out, prob = apply_checked(r, d)
    check("B5 电荷不守恒被拒", out is None and prob, str(prob))

    # B6 自键
    d = Delta(bond_changes=[("m1", "m1", 1)])
    out, prob = apply_checked(r, d)
    check("B6 自键被拒", out is None and prob, str(prob))

    # B7 添加重复原子
    d = Delta(added_atoms={"m1": Atom("C", 0, 0, 4, 0)})
    out, prob = apply_checked(r, d)
    check("B7 添加已存在的原子被拒", out is None and prob, str(prob))

    # 每条拒绝都必须有非空原因
    reasons_ok = True
    for d in [Delta(atom_changes=[("m99", 0, 0, 0)]),
              Delta(bond_changes=[("m1", "m2", 9)])]:
        out, prob = apply_checked(r, d)
        if out is not None or not prob:
            reasons_ok = False
    check("B8 拒绝时必带原因", reasons_ok)


def t_not_blame_input():
    print("\n=== C. 输入本来违规时，不冤枉 Δ ===")

    # 磷叶立德这类非常规价态：输入就违规，但 Δ 本身合法
    r = g("[CH3:1][P-:2]([CH3:3])([CH3:4])[CH3:5]")
    if r is None:
        check("C 构造非常规价态分子", False)
        return
    before = check_valence(r)
    print(f"    （输入本身的价态检查结果：{before or '无违规'}）")

    # 做一个完全无害的变化：把 m1 的一个 H 挪成显式？
    # 更直接：换一个确实违规但不涉及 Δ 的分子
    r2 = g("[PH4+:1]")
    if r2 is not None:
        before2 = check_valence(r2)
        # 改一个不相关原子的电荷？不行，电荷会不守恒。
        # 用「两个等价结构互换」：C 上的 H 数变化但总数守恒
        pass

    # 用一个稳妥的例子：输入含五价磷（P 允许 3/5，所以不违规）。
    # 换：输入里有个原子价态不在表中（金属），Δ 合法，不应被拒。
    r3 = g("[CH3:1][Li:2]")
    if r3 is not None:
        d = diff(r3, r3)  # 空 Δ
        out, prob = apply_checked(r3, d)
        check("C1 空 Δ 恒通过", out is not None and not prob, str(prob))

    # 关键检验：构造「输入违规 + Δ 与违规无关」的情形
    # 手改输入让它违规（不通过 Δ），再看 Δ 是否被冤枉
    r4 = g("[CH3:1][CH2:2][OH:3]")
    r4_bad = r4.copy()
    r4_bad.atoms["m3"] = Atom("O", 0, 0, 3, 3)  # 给 O 塞 3 个 H → 违规
    bad_before = check_valence(r4_bad)
    d = Delta(bond_changes=[("m1", "m2", 2)])   # 只是把 C-C 升成双键
    out, prob = apply_checked(r4_bad, d)
    print(f"    （人为制造输入违规：{bad_before}）")
    # 这个 Δ 会让 C1、C2 各多一根键，它们本来是 4 价 → 会变 5 价，所以应该被拒
    check("C2 输入违规 + Δ 造成新违规 → 被拒", out is None and prob, str(prob))

    # 若 Δ 不碰违规原子，应通过
    r5 = g("[CH3:1][CH2:2][OH:3]")
    r5_bad = r5.copy()
    r5_bad.atoms["m1"] = Atom("C", 0, 0, 5, 5)  # m1 五价（远离 Δ）
    d = Delta(atom_changes=[("m3", 0, 0, 1)])   # 只改 m3 的 H 数
    out, prob = apply_checked(r5_bad, d)
    check("C3 输入违规但与 Δ 无关 → 通过（不冤枉）",
          out is not None, str(prob))


def t_no_partial():
    print("\n=== D. 拒绝时不返回半成品 ===")
    r = g("[CH3:1][CH2:2][OH:3]")
    # 同时含合法与非法修改
    d = Delta(atom_changes=[("m2", 0, 0, 2), ("m1", 0, 0, 5)])
    out, prob = apply_checked(r, d)
    check("D1 部分非法 → 整体拒绝", out is None and prob)
    # 原图未被污染
    check("D2 原图未被修改", r.atoms["m1"].n_h == 3, str(r.atoms["m1"].n_h))

    check("D3 apply（无校验）仍能返回部分结果以做诊断",
          apply(r, d) is not None)


def t_errors_actionable():
    print("\n=== E. 错误信息可定位 ===")
    r = g("[CH3:1][CH2:2][OH:3]")

    # E1: 改 n_h 会先触发元素守恒，信息里应指出是哪个原子
    d = Delta(atom_changes=[("m1", 0, 0, 5)])
    out, prob = apply_checked(r, d)
    msg = " ".join(prob)
    check("E1 元素不守恒时指出具体原子", "m1" in msg, msg)

    # E2: 纯价态违规（元素守恒成立）也要能定位
    # 把 C1-C2 升成三键：C 的键级和 1→3，n_h 不变，元素守恒成立，但价态违规
    d2 = Delta(bond_changes=[("m1", "m2", 3)])
    out2, prob2 = apply_checked(r, d2)
    msg2 = " ".join(prob2)
    check("E2 价态违规时指出具体原子",
          out2 is None and ("m1" in msg2 or "m2" in msg2), msg2)
    check("E2b 信息含价态数值", "valence" in msg2, msg2)


# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("apply_checked 自检（状态转移可信性）")
    print("=" * 70)

    t_accept()
    t_accept_nh()
    t_stereo_isotope()
    t_reject()
    t_not_blame_input()
    t_no_partial()
    t_errors_actionable()

    print("\n" + "=" * 70)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    if ISSUES:
        print("\n未通过:")
        for i in ISSUES:
            print(f"  · {i}")
    print("=" * 70)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
