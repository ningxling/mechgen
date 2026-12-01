# -*- coding: utf-8 -*-
"""P3 ragged 批处理对抗测试（含 T5 无泄漏）。"""
from __future__ import annotations
import sys
import traceback
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p3 import features as F, batching as B
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta

DATA = ROOT / "data" / "flower_split_v1"


def real_chain():
    for rec in read_split(str(DATA), "val"):
        if rec.get("status") == "ok" and rec.get("graph0") and (rec.get("deltas") or []):
            g0 = dict_to_graph(rec["graph0"])
            d0 = dict_to_delta(rec["deltas"][0])
            nxt, probs = C.apply_checked(g0, d0, strict_valence=False)
            if nxt is not None and not probs:
                return rec["chain_id"], g0, d0, nxt
    raise RuntimeError("无合适链")


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}"); traceback.print_exc()

    graphs = []
    for rec in read_split(str(DATA), "val"):
        if rec.get("graph0"):
            graphs.append(dict_to_graph(rec["graph0"]))
            if len(graphs) >= 20:
                break
    vocab = F.FeatureVocab().fit(graphs)
    cid, g0, d0, nxt = real_chain()

    def ragged_integrity():
        s1 = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab, gold_delta=d0, gold_next=nxt)
        s2 = B.make_sample(cid, 1, "original", nxt, g0, nxt, None, vocab)
        batch = B.collate([s1, s2])
        n1 = s1.inputs["node_x_cat"].shape[0]; n2 = s2.inputs["node_x_cat"].shape[0]
        assert batch["node_x_cat"].shape[0] == n1 + n2, "节点拼接数错"
        assert np.array_equal(batch["node_ptr"], [0, n1, n1 + n2]), "node_ptr 错"
        ns = batch["node_sample"]
        assert (ns == 0).sum() == n1 and (ns == 1).sum() == n2, "node_sample 归属错"
        ei = batch["edge_index"]
        if ei.shape[1]:
            assert ei.max() < n1 + n2, "边索引越界"
        assert batch["batch_size"] == 2
    check("ragged 拼接指针/归属/边界完整", ragged_integrity)

    def roles_views():
        s = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab)
        t = s.inputs
        assert set(t["node_view"].tolist()) == {0, 1, 2}, "三视图缺失"
        assert set(t["node_role"].tolist()) == {0, 1, 2}, "三角色缺失"
        # view 与 role 一致
        assert np.array_equal(t["node_view"], t["node_role"])
    check("三视图角色 current/initial/target 正确", roles_views)

    def correspondence():
        s = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab)
        corr = s.inputs["corr_current_target"]
        assert corr.shape[0] > 0, "无对应关系"
        keys_cur = s.inputs["cores"][0]["keys"]; keys_tgt = s.inputs["cores"][2]["keys"]
        for i, j in corr:
            mi = g0.atoms[keys_cur[i]].map_id
            mj = nxt.atoms[keys_tgt[j]].map_id
            assert mi == mj and mi != 0, "对应关系 map 不匹配"
    check("correspondence 按 map_id 配对（非化学键）", correspondence)

    def no_leak():
        s = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab,
                          gold_delta=d0, gold_next=nxt, terminal_label=True)
        # gold 只在标签字段，不在 inputs
        assert s.gold_delta is d0 and s.gold_next is nxt
        assert "gold_delta" not in s.inputs and "gold_next" not in s.inputs
        assert "gold" not in str(list(s.inputs.keys())).lower()
        # inputs 不含下一状态化学身份
        assert "expect" not in s.inputs
    check("T5 gold Δ/下一状态隔离在标签，不进输入", no_leak)

    def map_not_feature():
        s = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab)
        t = s.inputs
        # map_id 只在 core（对应），不在 node_x_num 数值特征
        maps = np.array(t["cores"][0]["map_id"])
        num = t["node_x_num"][:len(maps)]
        # 数值特征列不应整体等于 map_id
        for col in range(num.shape[1]):
            assert not np.array_equal(num[:, col], maps.astype(np.float32)), "map_id 泄漏为数值特征"
    check("map_id 不作数值特征（仅 correspondence）", map_not_feature)

    def condition_unknown():
        s = B.make_sample(cid, 0, "original", g0, g0, nxt, None, vocab)
        assert s.inputs["condition_availability"] == "unknown"
        assert not s.inputs["condition_mask"].any()
    check("缺失条件 unknown（F7 在批中保持）", condition_unknown)

    print("\n" + "=" * 60)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 60)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
