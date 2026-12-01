# -*- coding: utf-8 -*-
"""阶段6：独立 benchmark 适配的对抗测试。"""
from __future__ import annotations
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2 import benchmark as B
from mechgen.p2.io import read_shard

OME = ROOT / "data" / "external" / "ome_bench" / "oMe_Gold.json"
ASSIGN = ROOT / "data" / "fingerprint_split_parallel_v1" / "assignments.jsonl.zst"
TMP = Path(r"D:\dsh vm工作区\.tmp")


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

    def valid_nonnull():
        # 防止「全部静默返回 None」导致负对照假通过
        for s in ("CC=O", "C=CO", "c1ccccc1", "F[C@H](Cl)Br"):
            assert B.canonical_identity(s) is not None, s
    check("合法 SMILES 身份非空(防静默 None)", valid_nonnull)

    def aromatic_kekule():
        a, b = B.canonical_identity("c1ccccc1"), B.canonical_identity("C1=CC=CC=C1")
        assert a is not None and b is not None
        assert a == b
    check("芳香/Kekulé 身份归一", aromatic_kekule)

    def tautomer_distinct():
        a, b = B.canonical_identity("C=CO"), B.canonical_identity("CC=O")
        assert a is not None and b is not None
        assert a != b
    check("互变异构身份不同", tautomer_distinct)

    def stereo_distinct():
        a, b = B.canonical_identity("F[C@H](Cl)Br"), B.canonical_identity("F[C@@H](Cl)Br")
        assert a is not None and b is not None
        assert a != b
    check("对映体身份不同", stereo_distinct)

    def invalid_none():
        assert B.canonical_identity("not_a_smiles") is None
    check("非法 SMILES 返回 None 不崩溃", invalid_none)

    def combine():
        g = B._combine_graph(["CC=O", "CC=O"])
        assert g is not None and len(g.atoms) > 0
    check("多碎片反应物合并为图", combine)

    cases = B.load_ome_gold(OME)

    def parse_counts():
        assert len(cases) == 196
        assert sum(c["n_steps"] for c in cases) == 858
        assert all(c["eval_mode"] == "state_identity" for c in cases)
        assert all(c["source"] == "oMe-Gold" for c in cases)
    check("oMe-Gold 解析 196 反应/858 步/状态身份模式", parse_counts)

    def build_real():
        out = TMP / "bench_probe_a"
        rep = B.build_benchmark(OME, ASSIGN, out)
        assert rep["cases"] == 196 and rep["eval_only"] is True
        assert rep["eval_mode"] == "state_identity"
        assert "decontamination" in rep
        rows = list(read_shard(out / "benchmark.jsonl.zst", strict=True))
        assert len(rows) == 196
        assert all(r["v"] == 1 for r in rows)
        assert len({r["case_id"] for r in rows}) == 196
    check("真实构建 196 例冻结评测集 + 去污染", build_real)

    def deterministic():
        ra = B.build_benchmark(OME, ASSIGN, TMP / "bench_probe_b")
        rb = B.build_benchmark(OME, ASSIGN, TMP / "bench_probe_c")
        for k in ("cases", "steps", "levels", "step_types", "decontamination"):
            assert ra[k] == rb[k], (k, ra[k], rb[k])
    check("重复构建化学字段确定", deterministic)

    print("\n" + "=" * 64)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 64)
    return 0 if all(v for _, v, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
