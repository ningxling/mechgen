# -*- coding: utf-8 -*-
"""阶段5：反应指纹/共振规范化的对抗测试。"""
from __future__ import annotations

import json
import sys
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

import mechgen.core as C
from mechgen.p2 import reaction_fingerprint as F

DATA = ROOT / "data" / "flower"
VIEW = F.TV.DEFAULT_ROOT
TMP = Path(r"D:\dsh vm工作区\.tmp")


def g(s: str) -> C.Graph:
    m = Chem.MolFromSmiles(s, sanitize=True)
    assert m is not None, s
    return C.from_rdkit(m, fill_missing_maps=True)


def main():
    checks = []

    def check(name, fn):
        try:
            fn()
            checks.append((name, True, ""))
            print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False, str(e)))
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()

    def canonical_same():
        a = g("c1ccccc1")
        b = g("C1=CC=CC=C1")
        sa, ia = F.canonical_resonance_smiles(a)
        sb, ib = F.canonical_resonance_smiles(b)
        assert sa == sb, (sa, sb, ia, ib)
    check("苯的芳香/Kekulé 写法归一", canonical_same)

    def map_and_fragment_invariance():
        a = g("CCO.O")
        b = g("O.CCO")
        sa, _ = F.canonical_resonance_smiles(a)
        sb, _ = F.canonical_resonance_smiles(b)
        assert sa == sb
        m = Chem.MolFromSmiles("CC(=O)[O-]")
        g1 = C.from_rdkit(m, fill_missing_maps=True)
        g2 = C.Graph(
            atoms={k: replace(v, map_id=(v.map_id + 1000))
                   for k, v in g1.atoms.items()},
            bonds=dict(g1.bonds), stereo_bonds=dict(g1.stereo_bonds),
            stereo_atoms=dict(g1.stereo_atoms), bond_dirs=dict(g1.bond_dirs))
        f1, _ = F.reaction_fingerprint(g1, a)
        f2, _ = F.reaction_fingerprint(g2, a)
        assert f1 == f2
    check("碎片顺序和 map_id 数字变化不影响指纹", map_and_fragment_invariance)

    def negative_tautomer():
        fa, _ = F.reaction_fingerprint(g("C=CO"), g("C=CO"))
        fb, _ = F.reaction_fingerprint(g("CC=O"), g("CC=O"))
        assert fa != fb
    check("互变异构/H 移动不被误合并", negative_tautomer)

    def negative_connectivity():
        fa, _ = F.reaction_fingerprint(g("CCO"), g("CCO"))
        fb, _ = F.reaction_fingerprint(g("COC"), g("COC"))
        assert fa != fb
    check("不同重原子连接不合并", negative_connectivity)

    def negative_charge():
        fa, _ = F.reaction_fingerprint(g("[NH4+]"), g("[NH4+]"))
        fb, _ = F.reaction_fingerprint(g("N"), g("N"))
        assert fa != fb
    check("不同电荷不合并", negative_charge)

    def negative_isotope():
        fa, _ = F.reaction_fingerprint(g("[13CH4]"), g("[13CH4]"))
        fb, _ = F.reaction_fingerprint(g("[CH4]"), g("[CH4]"))
        assert fa != fb
    check("不同同位素不合并", negative_isotope)

    def negative_stereo():
        a = g("F[C@H](Cl)Br")
        b = g("F[C@@H](Cl)Br")
        fa, da = F.reaction_fingerprint(a, a)
        fb, db = F.reaction_fingerprint(b, b)
        assert fa != fb
        assert da["initial"]["fallback"] == "stereo_passthrough"
    check("对映体不合并且立体输入不盲目枚举", negative_stereo)

    def deterministic():
        a = g("O=C1CCCCC1")
        s1, i1 = F.canonical_resonance_smiles(a)
        s2, i2 = F.canonical_resonance_smiles(a)
        assert s1 == s2 and i1 == i2
        assert F.assign_split("0" * 24) == F.assign_split("0" * 24)
    check("同输入重复计算完全确定", deterministic)

    def split_distribution():
        fps = [f"{i:024x}" for i in range(10000)]
        counts = {k: 0 for k in ("train", "val", "test")}
        for fp in fps:
            counts[F.assign_split(fp)] += 1
        assert all(counts.values())
        assert 7000 <= counts["train"] <= 9000
        assert 500 <= counts["val"] <= 1500
        assert 500 <= counts["test"] <= 1500
    check("哈希 8:1:1 切分分布合理", split_distribution)

    def empty_fails():
        try:
            F.canonical_resonance_smiles(C.Graph())
        except ValueError:
            pass
        else:
            raise AssertionError("空图未拒绝")
        try:
            F.assign_split("")
        except ValueError:
            pass
        else:
            raise AssertionError("空指纹未拒绝")
    check("空图/空指纹 fail closed", empty_fails)

    def safe_gate():
        m = Chem.MolFromSmiles("CCO")
        f = Chem.RWMol(m)
        f.RemoveBond(0, 1)
        assert not F._safe_form(m, f.GetMol())
    check("候选骨架变化被安全闸门拒绝", safe_gate)

    def real_contexts():
        if not (VIEW / "manifest.json").exists():
            raise RuntimeError("训练视图不存在")
        outs = []
        for tag in ("fp_test_a", "fp_test_b"):
            out = TMP / tag
            rep = F.build_assignments(DATA, VIEW, out,
                                      splits=("val",), limit_per_split=5)
            outs.append(rep)
        a, b = outs
        for k in ("chains", "unique_fingerprints", "matrix"):
            assert a[k] == b[k], (k, a[k], b[k])
        assert a["chains"] == 5
        pa = TMP / "fp_test_a" / "assignments.jsonl.zst"
        rows = list(F.read_shard(pa, strict=True))
        assert len(rows) == 5
        assert len({r["chain_id"] for r in rows}) == 5
        assert all(r["new_split"] in ("train", "val", "test") for r in rows)
    check("真实链指纹分配可重放且链 ID 不重复", real_contexts)

    print("\n" + "=" * 68)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 68)
    for name, ok, msg in checks:
        if not ok:
            print(f"  [失败] {name}: {msg}")
    return 0 if all(v for _, v, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
