# -*- coding: utf-8 -*-
"""P3 候选步 T4/T9/T10 对抗测试。"""
from __future__ import annotations
import sys
import traceback
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdkit import Chem
import mechgen.core as C
from mechgen.p3 import candidate as K


def g_from(smi):
    return C.from_rdkit(Chem.MolFromSmiles(smi), fill_missing_maps=True)


def real_step():
    """取一个真实 ok 链的首个 original 步（保证化学合法）。"""
    from mechgen.p2.io import read_split
    from mechgen.p2.schema import dict_to_graph, dict_to_delta
    data = ROOT / "data" / "flower_split_v1"
    for rec in read_split(str(data), "val"):
        if rec.get("status") == "ok" and rec.get("graph0"):
            ds = rec.get("deltas") or []
            if ds and ds[0].get("kind") == "original":
                g = dict_to_graph(rec["graph0"])
                d = dict_to_delta(ds[0])
                nxt, probs = C.apply_checked(g, d, strict_valence=False)
                if nxt is not None and not probs:
                    return g, d, nxt
    raise RuntimeError("无合适真实步")


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}"); traceback.print_exc()

    def t4_order_independent():
        ae = [("m1", 1, 0, 0), ("m2", -1, 0, 0)]
        be = [("m1", "m2", 1), ("m2", "m3", 2)]
        d1 = K.assemble_delta(ae, be)
        d2 = K.assemble_delta(list(reversed(ae)), list(reversed(be)))
        assert K.canonical_delta_key(d1) == K.canonical_delta_key(d2), "编辑顺序改变了 Δ 键"
        # 键端点顺序无关
        d3 = K.assemble_delta(ae, [("m2", "m1", 1), ("m3", "m2", 2)])
        assert K.canonical_delta_key(d1) == K.canonical_delta_key(d3), "键端点顺序未规范化"
    check("T4 同组编辑不同顺序→同一候选键", t4_order_independent)

    def t9_dedup_invalid():
        g, d_valid, _ = real_step()
        c_valid = K.execute_candidate(g, d_valid)
        # 非法：键连到不存在原子
        o = list(g.atoms.keys())[0]
        d_bad = C.Delta(bond_changes=[(o, "m999999", 1)])
        c_bad = K.execute_candidate(g, d_bad)
        assert c_valid.valid, "合法真实候选被判非法"
        assert not c_bad.valid, "非法候选未被拒绝"
        cands = [c_valid, K.execute_candidate(g, d_valid), c_bad]
        ded = K.dedup_candidates(cands)
        valid_n = sum(c.valid for c in ded)
        assert valid_n == 1, f"重复有效候选未合并: {valid_n}"
    check("T9 非法拒绝 + 重复Δ/next-state 合并", t9_dedup_invalid)

    def t10_terminal():
        g, d, nxt = real_step()
        c = K.execute_candidate(g, d, target=nxt)
        assert c.valid and c.terminal_match, "达到目标未判终态"
        c2 = K.execute_candidate(g, d, target=g)
        assert not c2.terminal_match, "未达目标误判终态"
        assert K.dedup_candidates([]) == []
    check("T10 终态完整判等 + 空池不自动终止", t10_terminal)

    def unsupported_flag():
        g = g_from("CCO")
        c = g_from("CC[O-]")
        # 构造含立体/同位素变化的 Δ
        d = C.Delta(isotope_changes=[("m1", 13)], stereo_changes=[("m1", "m2", 1)])
        unsup = K.unsupported_actions(d)
        assert "isotope" in unsup and "stereo" in unsup, "零覆盖动作未标记"
        # 首版支持动作不含 unsupported
        d2 = C.Delta(atom_changes=[("m1", 1, 0, 0)], bond_changes=[("m1", "m2", 2)])
        assert K.unsupported_actions(d2) == [], "支持动作误标 unsupported"
    check("首版 unsupported_action 标记（零覆盖动作）", unsupported_flag)

    def oracle_isolation():
        g, d, gold = real_step()
        c = K.inject_gold_oracle(g, gold)
        assert c.source == "oracle", "Oracle 候选未标 source"
        assert c.valid, "Oracle Δ 执行失败"
        cp = K.execute_candidate(g, d)
        assert cp.source == "proposal"
    check("Oracle 注入隔离（source 标记，不进主路径）", oracle_isolation)

    def radical_supported():
        d = C.Delta(atom_changes=[("m1", 0, 1, 0)])  # 自由基变化
        assert K.unsupported_actions(d) == [], "自由基应首版支持"
        assert "radical" in K.SUPPORTED_ACTIONS
    check("自由基首版支持（用户决策2）", radical_supported)

    print("\n" + "=" * 60)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 60)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
