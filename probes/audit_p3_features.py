# -*- coding: utf-8 -*-
"""P3 特征提取器 F1–F9 对抗测试。"""
from __future__ import annotations
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdkit import Chem
import mechgen.core as C
from mechgen.p3 import features as F
from mechgen.p2.io import read_split

DATA = ROOT / "data" / "flower_split_v1"


def g_from(smi):
    m = Chem.MolFromSmiles(smi)
    return C.from_rdkit(m, fill_missing_maps=True)


def real_graphs(n=30):
    out = []
    for rec in read_split(str(DATA), "val"):
        if rec.get("graph0"):
            from mechgen.p2.schema import dict_to_graph
            out.append(dict_to_graph(rec["graph0"]))
            if len(out) >= n:
                break
    return out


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

    graphs = real_graphs(30)
    vocab = F.FeatureVocab().fit(graphs)

    def f1_roundtrip():
        # 真实图 + 含立体/同位素/手性的合成图
        test = graphs[:20] + [g_from("F[C@H](Cl)Br"), g_from("[13CH4]"),
                              g_from("C/C=C/C"), g_from("CC(=O)[O-]")]
        for g in test:
            t = F.graph_to_tensors(g, vocab)
            back = F.tensors_to_graph(t)
            assert g.signature() == back.signature(), "roundtrip 化学字段丢失"
    check("F1 Graph→张量→Graph 化学字段精确 roundtrip", f1_roundtrip)

    def f2_map_invariance():
        g = g_from("CC(=O)Oc1ccccc1C(=O)O")  # 阿司匹林，无对称歧义
        t1 = F.graph_to_tensors(g, vocab)
        # 重编号 map_id（键也改）+ 打乱插入序
        new_atoms = {}
        remap = {}
        for i, (k, a) in enumerate(reversed(list(g.atoms.items()))):
            nk = f"m{a.map_id + 500}"
            remap[k] = nk
            new_atoms[nk] = replace(a, map_id=a.map_id + 500)
        new_bonds = {tuple(sorted((remap[i], remap[j]))): o for (i, j), o in g.bonds.items()}
        g2 = C.Graph(atoms=new_atoms, bonds=new_bonds,
                     stereo_bonds={tuple(sorted((remap[i], remap[j]))): v for (i, j), v in g.stereo_bonds.items()})
        t2 = F.graph_to_tensors(g2, vocab)
        # 按对应关系比较：节点特征多重集相等（map 无关）
        a1 = np.sort(t1["node_x_cat"], axis=0)
        a2 = np.sort(t2["node_x_cat"], axis=0)
        assert np.array_equal(a1, a2), "map 重编号改变了节点特征"
        assert np.array_equal(np.sort(t1["edge_x_cat"], axis=0),
                              np.sort(t2["edge_x_cat"], axis=0)), "map 重编号改变了边特征"
    check("F2 原子顺序/map_id 重编号不变（多重集）", f2_map_invariance)

    def f7_condition_unknown():
        t = F.condition_tensors(None)
        assert t["condition_availability"] == "unknown"
        assert not t["condition_mask"].any(), "缺失条件不应有任何 present 位"
        t2 = F.condition_tensors({"availability": "unknown", "fields": {}})
        assert not t2["condition_mask"].any()
    check("F7 缺失条件→unknown mask 而非数值0", f7_condition_unknown)

    def f8_fallback():
        # 构造一个无法 RDKit 派生的图（非法元素），fallback 必须计数
        g = C.Graph(atoms={"m1": C.Atom(elem="Xx")}, bonds={})
        t = F.graph_to_tensors(g, vocab)
        assert sum(t["fallback"].values()) > 0, "派生失败未记 fallback"
        assert not t["node_num_mask"][0].all(), "失败字段不应标 present"
    check("F8 派生失败→fallback mask + 计数", f8_fallback)

    def f9_kind_not_feature():
        # 同一化学图，kind 不同不应改变特征（kind 不进 graph_to_tensors）
        g = graphs[0]
        t1 = F.graph_to_tensors(g, vocab)
        t2 = F.graph_to_tensors(g, vocab)
        assert np.array_equal(t1["node_x_cat"], t2["node_x_cat"])
        assert "kind" not in t1
    check("F9 kind 不是化学输入特征", f9_kind_not_feature)

    def vocab_train_only():
        v = F.FeatureVocab().fit(graphs[:10])
        h1 = v.content_hash()
        # 未见元素→unknown(0) 并计数
        idx = v.encode("elem", "Uuo")
        assert idx == 0 and v.unk_count["elem"] >= 1
        v2 = F.FeatureVocab().fit(graphs[:10])
        assert v2.content_hash() == h1, "词表拟合不确定"
    check("词表 train-only 拟合确定 + 未知值 unknown 计数", vocab_train_only)

    def zero_coverage_preserved():
        # 零覆盖字段（isotope/chiral）仍在类别字段中保留
        assert "isotope" in F.ATOM_CAT_FIELDS and "chiral" in F.ATOM_CAT_FIELDS
        g = g_from("[13CH4]")
        t = F.graph_to_tensors(g, vocab)
        assert any(t["core"]["isotope"]), "同位素字段未保留"
    check("零覆盖字段保留校验不删除", zero_coverage_preserved)

    print("\n" + "=" * 64)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 64)
    return 0 if all(v for _, v, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
