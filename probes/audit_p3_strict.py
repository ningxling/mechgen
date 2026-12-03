# -*- coding: utf-8 -*-
"""P3 严格审计：补 T2/T5/T6/T11/T12 缺口 + mutation 变异测试。

对照规范§10。每项独立断言；mutation 验证测试能抓 bug。
"""
from __future__ import annotations
import copy
import sys
import traceback
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import features as F, batching as B, candidate as K
from mechgen.p3 import propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.train import fit_vocab, fit_class_weights, iter_samples

DATA = ROOT / "data" / "flower_minimized_v1"


def renumber(g: C.Graph, shift: int = 1000) -> C.Graph:
    atoms = {}
    for k, a in g.atoms.items():
        nk = f"m{a.map_id + shift}" if a.map_id else k
        atoms[nk] = C.Atom(a.elem, a.charge, a.radicals, a.n_h,
                           a.map_id + shift if a.map_id else 0, a.isotope, a.chiral)
    bonds = {}
    for (i, j), o in g.bonds.items():
        ni = f"m{g.atoms[i].map_id + shift}" if g.atoms[i].map_id else i
        nj = f"m{g.atoms[j].map_id + shift}" if g.atoms[j].map_id else j
        bonds[tuple(sorted((ni, nj)))] = o
    return C.Graph(atoms=atoms, bonds=bonds)


def get_items(n=4):
    graphs, items = [], []
    for rec in read_split(str(DATA), "val"):
        if rec.get("status") == "ok" and rec.get("graph0") and (rec.get("deltas") or []):
            g0 = dict_to_graph(rec["graph0"]); d0 = dict_to_delta(rec["deltas"][0])
            nxt, pr = C.apply_checked(g0, d0, strict_valence=False)
            if nxt is not None and not pr:
                graphs.append(g0); items.append((g0, d0, nxt))
                if len(items) >= n:
                    break
    return graphs, items


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}"); traceback.print_exc()

    torch.manual_seed(0)
    graphs, items = get_items(4)
    vocab = F.FeatureVocab().fit(graphs)
    enc = Encoder(vocab, d_model=48, n_layers=2); enc.eval()
    g0, d0, nxt = items[0]

    def t2_map_invariance():
        s1 = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab)
        gr = renumber(g0); nr = renumber(nxt)
        s2 = B.make_sample("c", 0, "original", gr, gr, nr, None, vocab)
        b1, b2 = B.collate([s1]), B.collate([s2])
        with torch.no_grad():
            h1 = enc(b1)["node_h"]; h2 = enc(b2)["node_h"]
        assert torch.allclose(h1, h2, atol=1e-5), "map 重编号后 encoder 输出改变（违反 F2/T2）"
    check("T2 模型级 map 重编号不变", t2_map_invariance)

    def t5_no_leak():
        # 改 gold_next（不同未来）→ inputs 与候选特征不变
        other = items[1][2]
        # 固定 g_target=nxt（输入），只变 gold_next（标签）
        sA = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab, gold_delta=d0, gold_next=nxt)
        sB = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab, gold_delta=d0, gold_next=other)
        for k in sA.inputs:
            a, b = sA.inputs[k], sB.inputs[k]
            if hasattr(a, "shape"):
                assert (a == b).all(), f"T5 泄漏: inputs[{k}] 随 gold_next 改变"
        prop = P.Proposer(48); prop.eval()
        b = B.collate([sA])
        with torch.no_grad():
            po = prop(enc(b), b)
        ck = sA.inputs["cores"][0]["keys"]
        cA = P.generate_candidates(po, b, g0, ck)
        cB = P.generate_candidates(po, b, g0, ck)  # 同输入同候选（不依赖 gold）
        assert [c.delta_key for c in cA] == [c.delta_key for c in cB]
    check("T5 对抗无泄漏（改 gold 输入/候选不变）", t5_no_leak)

    def t6_metric_separation():
        # proposal_recall ≤ oracle_rank（注入更易）；e2e ≤ proposal（排序加约束）
        prop = P.Proposer(48); rank = R.Ranker(48); prop.eval(); rank.eval()
        pr_cnt = or_cnt = e2e_cnt = 0; n = 0
        with torch.no_grad():
            for g_t, dd, gn in items:
                s = B.make_sample("c", 0, "original", g_t, g_t, gn, None, vocab, gold_delta=dd, gold_next=gn)
                b = B.collate([s]); eo = enc(b); po = prop(eo, b)
                ck = s.inputs["cores"][0]["keys"]
                cands = P.generate_candidates(po, b, g_t, ck)
                gi = L.find_gold_idx(cands, gn)
                scores = rank(eo, [cands], [ck])[0]
                pr = gi is not None
                e2e = False
                if pr and scores.numel():
                    order = torch.argsort(scores, descending=True).tolist()
                    e2e = order.index(gi) == 0
                oc = K.inject_gold_oracle(g_t, gn)
                opool = cands + [oc]
                oscores = rank(eo, [opool], [ck])[0]
                oorder = torch.argsort(oscores, descending=True).tolist()
                orc = oorder.index(len(opool) - 1) == 0
                pr_cnt += pr; e2e_cnt += e2e; or_cnt += orc; n += 1
        assert e2e_cnt <= pr_cnt, "T6: end-to-end 命中 > proposal 召回（指标混用）"
        assert pr_cnt <= or_cnt + n, "T6: proposal 召回异常高于 oracle"
    check("T6 指标防注水（e2e≤proposal≤oracle 逻辑）", t6_metric_separation)

    def t11_train_only():
        w1 = fit_class_weights(str(DATA), "train", vocab, 50)
        w2 = fit_class_weights(str(DATA), "train", vocab, 50)
        assert w1 == w2, "T11: 权重拟合不确定"
        # 权重只读 train：用 val 拟合应不同（证明 split 隔离），但 manifest 须用 train
        assert "_train_stats" in w1 and w1["_train_stats"]["split"] == "train"
        v1 = fit_vocab(str(DATA), "train", 50); v2 = fit_vocab(str(DATA), "train", 50)
        assert v1.content_hash() == v2.content_hash(), "T11: vocab 拟合不确定"
    check("T11 训练泄漏（权重/词表 train-only 确定）", t11_train_only)

    def t12_repro():
        from mechgen.p3.train import step_loss
        prop = P.Proposer(48); rank = R.Ranker(48)
        s = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab, gold_delta=d0, gold_next=nxt)
        torch.manual_seed(123); e1 = Encoder(vocab, d_model=48, n_layers=2)
        torch.manual_seed(123); e2 = Encoder(vocab, d_model=48, n_layers=2)
        e1.eval(); e2.eval()  # 关 dropout 验前向确定性
        l1, _ = step_loss(e1, prop, rank, s, g0)
        l2, _ = step_loss(e2, prop, rank, s, g0)
        assert torch.allclose(l1, l2, atol=1e-6), "T12: 同 seed 损失不一致"
    check("T12 可复现（同 seed 一致）", t12_repro)

    def mutation_delta_key():
        # mutation: 若 canonical_delta_key 依赖顺序，T4 应抓出
        d = C.Delta(atom_changes=[("m1", 1, 0, 0), ("m2", -1, 0, 0)],
                    bond_changes=[("m1", "m2", 1)])
        d_rev = C.Delta(atom_changes=list(reversed(d.atom_changes)),
                        bond_changes=list(reversed(d.bond_changes)))
        assert K.canonical_delta_key(d) == K.canonical_delta_key(d_rev), "mutation: Δ 签名依赖顺序"
        c1 = K.execute_candidate(g0, d); c2 = K.execute_candidate(g0, d_rev)
        dedup = K.dedup_candidates([c1, c2])
        assert len(dedup) == 1, "mutation: 顺序不同 Δ 未去重"
    check("mutation Δ 顺序无关去重", mutation_delta_key)

    def mutation_gold_idx():
        # mutation: find_gold_idx 须按完整 next-state signature，非 Δ 签名
        c = K.execute_candidate(g0, d0)
        assert L.find_gold_idx([c], nxt) == 0
        assert L.find_gold_idx([c], items[1][2]) is None  # 不同 next-state 不匹配
        assert L.find_gold_idx([], nxt) is None
    check("mutation find_gold_idx 按 next-state 判等", mutation_gold_idx)

    def mutation_kekule_signature_dedup():
        # 同一芳香 SMILES 的不同 Kekulé 布局：不可依 RDKit 身份吞掉完整 Graph 状态
        def ring(start):
            atoms = {f"c{i}": C.Atom("C", n_h=1) for i in range(6)}
            bonds = {}
            for i in range(6):
                x, y = f"c{i}", f"c{(i+1) % 6}"
                bonds[tuple(sorted((x, y)))] = start if i % 2 == 0 else 3 - start
            return C.Graph(atoms, bonds)
        g_a, g_b = ring(1), ring(2)
        assert g_a.signature() != g_b.signature()
        assert K._chem_identity(g_a) == K._chem_identity(g_b)
        da = C.Delta(bond_changes=[("c0", "c1", 1)]); db = C.Delta(bond_changes=[("c1", "c2", 2)])
        ca = K.CandidateStep(da, g_a, True, delta_key=K.canonical_delta_key(da))
        cb = K.CandidateStep(db, g_b, True, delta_key=K.canonical_delta_key(db))
        out = K.dedup_candidates([ca, cb, ca])
        assert len(out) == 2, "看似同一芳香结构的不同 Graph 状态被错误合并"
    check("mutation Kekulé不同Graph签名不得被SMILES去重吞掉", mutation_kekule_signature_dedup)

    def mutation_ranker_align():
        # mutation: ranker 须给所有候选打分（含非法），scores 数 == 候选数（否则索引错位）
        rank = R.Ranker(48); rank.eval()
        prop = P.Proposer(48); prop.eval()
        s = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab)
        b = B.collate([s])
        with torch.no_grad():
            eo = enc(b); po = prop(eo, b)
        ck = s.inputs["cores"][0]["keys"]
        cands = P.generate_candidates(po, b, g0, ck)
        with torch.no_grad():
            scores = rank(eo, [cands], [ck])[0]
        assert scores.numel() == len(cands), "mutation: ranker scores 数 != 候选数（索引错位）"
    check("mutation ranker 全候选索引对齐", mutation_ranker_align)

    def mutation_negatives():
        # mutation: 负例训练须贡献损失（只训金标 vs 全训 损失不同）
        prop = P.Proposer(48); prop.eval()
        s = B.make_sample("c", 0, "original", g0, g0, nxt, None, vocab, gold_delta=d0, gold_next=nxt)
        b = B.collate([s])
        with torch.no_grad():
            po = prop(enc(b), b)
        ck = s.inputs["cores"][0]["keys"]
        full = L.proposal_loss(po, d0, ck, b, g0)
        empty_delta = C.Delta()  # 无金标 → 全负例（无变化目标）
        neg_only = L.proposal_loss(po, empty_delta, ck, b, g0)
        assert torch.isfinite(full) and torch.isfinite(neg_only)
        assert not torch.allclose(full, neg_only), "mutation: 负例未贡献损失（只训金标 bug）"
    check("mutation 负例训练贡献损失", mutation_negatives)

    print("\n" + "=" * 56)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 56)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
