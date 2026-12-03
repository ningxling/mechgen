# -*- coding: utf-8 -*-
"""P3 批处理训练审计：等价性（批 vs 逐样本）+ 无 RDKit 提速验证。"""
from __future__ import annotations
import os
import sys
import time
import types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from mechgen.p3.train import fit_vocab, fit_class_weights
from mechgen.p3.train_batched import batch_loss, CachedCand

DATA = ROOT / "data" / "flower_minimized_v1"
CACHE = ROOT / "data" / "p3_cache_test"


def main():
    checks = []

    def check(name, fn):
        try:
            fn(); checks.append((name, True)); print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False)); print(f"  [FAIL] {name}: {e}")
            import traceback; traceback.print_exc()

    torch.manual_seed(0)
    vocab = fit_vocab(str(DATA), "train", 300)
    weights = fit_class_weights(str(DATA), "train", vocab, 300)
    recs = list(read_cache(CACHE))[:8]

    def t_encoder_batch_safe():
        enc = Encoder(vocab, d_model=48, n_layers=2); enc.eval()
        samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs[:4]]
        with torch.no_grad():
            hb = enc(B.collate(samples))["node_h"]
            nptr = B.collate(samples)["node_ptr"]
            for s, r in enumerate(recs[:4]):
                hs = enc(B.collate([types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"])]))["node_h"]
                assert torch.allclose(hb[nptr[s]:nptr[s + 1]], hs, atol=1e-5), f"样本{s}批/单编码不一致"
    check("编码器批安全（批==逐样本）", t_encoder_batch_safe)

    def t_batch_equiv():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48); rank = R.Ranker(48)
        enc.eval(); prop.eval(); rank.eval()
        batch = recs[:4]
        with torch.no_grad():
            lb, _ = batch_loss(enc, prop, rank, batch, weights, torch.device("cpu"))
            # 逐样本参考（同缓存候选）
            tot = torch.zeros(())
            for r in batch:
                bs = B.collate([types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"])])
                eo = enc(bs); po = prop(eo, bs)
                gt = dict_to_graph(r["g_t"]); gd = dict_to_delta(r["gold_delta"])
                ck = r["inputs"]["cores"][0]["keys"]
                pl = L.proposal_loss(po, gd, ck, bs, gt, weights)
                cands = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in r["candidates"]]
                gi = next((i for i, c in enumerate(cands) if c.valid and c.sig == r["gold_next_sig"]), None)
                sc = rank(eo, [cands], [ck])[0]
                tot = tot + pl + L.rank_loss(sc, gi)["loss"]
            lp = tot / len(batch)
        assert torch.allclose(lb, lp, atol=1e-5), f"批损失{lb} != 逐样本{lp}"
    check("批训练损失==逐样本（切片正确）", t_batch_equiv)

    def t_no_rdkit_speed():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48); rank = R.Ranker(48)
        batch = recs[:8]
        t = time.time()
        for _ in range(10):
            loss, _ = batch_loss(enc, prop, rank, batch, weights, torch.device("cpu"))
            loss.backward()
        dt = (time.time() - t) / 10 / len(batch)
        print(f"    批训练每步 {dt*1000:.1f}ms（无 RDKit；朴素含候选生成 ~221ms）")
        if os.environ.get("P3_AUDIT_PERF_STRICT") == "1":
            assert dt < 0.05, f"空闲严格性能门槛：每步{dt*1000:.0f}ms 仍偏慢（应远低于221ms）"
    if os.environ.get("P3_AUDIT_PERF_STRICT") == "1":
        check("无 RDKit 提速（空闲严格门槛每步<50ms）", t_no_rdkit_speed)
    else:
        # 墙钟计时受并行预计算/其他负载影响，不作为数值/化学等价门禁
        t_no_rdkit_speed()
        print("  [INFO] 性能仅观测；空闲时用 P3_AUDIT_PERF_STRICT=1 验收")

    def t_proposer_batch_safe():
        from mechgen.p3 import candidate as K
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48)
        enc.eval(); prop.eval()
        samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs[:4]]
        b = B.collate(samples)
        jacs = []
        with torch.no_grad():
            eo = enc(b); po = prop(eo, b)
            for s, r in enumerate(recs[:4]):
                bs = B.collate([types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"])])
                pos = prop(enc(bs), bs)
                sl = P.slice_prop_out(po, s, b)
                for key in ("center_logit", "charge_logit", "radical_logit", "bond_logit"):
                    assert torch.allclose(sl[key], pos[key], atol=1e-4), f"样本{s} {key} 批/单不一致"
                # 候选池级等价（raw pair 的 topk 同分微翻转经合法性过滤后收敛）
                gt = dict_to_graph(r["g_t"]); ck = r["inputs"]["cores"][0]["keys"]
                cb = P.generate_candidates(sl, bs, gt, ck)
                cs_ = P.generate_candidates(pos, bs, gt, ck)
                kb = set(K.canonical_delta_key(c.delta) for c in cb)
                ks = set(K.canonical_delta_key(c.delta) for c in cs_)
                jacs.append(len(kb & ks) / len(kb | ks) if (kb | ks) else 1.0)
        avg = sum(jacs) / len(jacs)
        assert avg > 0.9, f"候选池平均 Jaccard {avg:.3f} 过低（{[round(j,3) for j in jacs]}）"
    check("提议器批安全（logits一致+候选池平均Jaccard>0.9）", t_proposer_batch_safe)

    def t_fast_targets():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48)
        enc.eval(); prop.eval()
        rs = recs[:6]
        for r in rs:
            r["targets"] = L.precompute_targets(dict_to_graph(r["g_t"]),
                                                dict_to_delta(r["gold_delta"]), r["inputs"]["cores"][0]["keys"])
        samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in rs]
        b = B.collate(samples)
        rec_fast = [{"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
                     "cur_keys": r["inputs"]["cores"][0]["keys"], "targets": r["targets"]} for r in rs]
        rec_loop = [{k: v for k, v in r.items() if k != "targets"} for r in rec_fast]
        with torch.no_grad():
            eo = enc(b); po = prop(eo, b)
            fast = L.proposal_loss_batched(po, b, rec_fast, weights)
            loop = L.proposal_loss_batched(po, b, rec_loop, weights)
            nptr = b["node_ptr"]; ref = torch.zeros(())
            for s, r in enumerate(rec_loop):
                po_s = P.slice_prop_out(po, s, b)
                bs = B.collate([samples[s]])
                ref = ref + L.proposal_loss(po_s, r["gold_delta"], r["cur_keys"], bs, r["g_t"], weights)
            ref = ref / len(rs)
        assert torch.allclose(fast, loop, atol=1e-5), f"fast {fast} != loop {loop}"
        assert torch.allclose(fast, ref, atol=1e-5), f"fast {fast} != 逐样本 {ref}"
    check("预计算目标快速路径==循环==逐样本", t_fast_targets)

    def t_ranker_batched():
        enc = Encoder(vocab, d_model=48, n_layers=2); rank = R.Ranker(48)
        enc.eval(); rank.eval()
        rs = recs[:6]
        samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in rs]
        b = B.collate(samples)
        cands = [[CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in r["candidates"]] for r in rs]
        cks = [r["inputs"]["cores"][0]["keys"] for r in rs]
        feats = [R.Ranker.cand_feats(c, ck) for c, ck in zip(cands, cks)]
        with torch.no_grad():
            eo = enc(b)
            sb = rank.forward_batched(eo, feats)
            sf = rank(eo, cands, cks)
        assert len(sb) == len(sf)
        for a, c in zip(sb, sf):
            assert torch.allclose(a, c, atol=1e-5), "ranker 批/逐样本不一致"
    check("②ranker跨样本批打分==逐样本", t_ranker_batched)

    def t_pairs_vectorized():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48)
        enc.eval(); prop.eval()
        samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in recs[:6]]
        b = B.collate(samples)
        with torch.no_grad():
            eo = enc(b); h = eo["node_h"]; nv = eo["node_view"]; ns = eo["node_sample"]
            cur = torch.where(nv == 0)[0]; cs = ns[cur]
            cl = prop.center(h[cur]).squeeze(-1); dev = h.device
            vl, vs, vu, vv = P._pairs_vectorized(cl, cs, cur, 6, prop.n_center, prop.top_pairs, dev)
            ll, ls, lu, lv = P._pairs_loop(cl, cs, cur, 6, prop.n_center, prop.top_pairs, dev)
        assert vl == ll, "pair_local 向量化/循环不一致"
        assert torch.equal(vs, ls) and torch.equal(vu, lu) and torch.equal(vv, lv), "pair sample/pu/pv 不一致"
    check("③proposer pair向量化==逐样本循环", t_pairs_vectorized)

    print("\n" + "=" * 56)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 56)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
