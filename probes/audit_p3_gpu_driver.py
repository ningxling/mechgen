# -*- coding: utf-8 -*-
"""P3 GPU 训练驱动审计：val_metric 正确性 / 续训==连续 / lr 调度 / 批量化 proposal 边界。"""
from __future__ import annotations
import sys
import types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import batching as B, propose as P, ranker as R, losses as L
from mechgen.p3.encoder import Encoder
from mechgen.p3.train import fit_vocab, fit_class_weights
from mechgen.p3.train_batched import (batch_loss, val_metric, train, iter_batches, CachedCand)
from mechgen.p3.precompute import read_cache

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
    torch.set_num_threads(1)  # 单线程消除 CPU 多线程 FP 非确定，验续训比特等价
    vocab = fit_vocab(str(DATA), "train", 300)
    weights = fit_class_weights(str(DATA), "train", vocab, 300)
    recs = list(read_cache(CACHE))

    def t_batched_single_equiv():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48); enc.eval(); prop.eval()
        r = recs[0]
        b = B.collate([types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"])])
        eo = enc(b); po = prop(eo, b)
        records = [{"g_t": dict_to_graph(r["g_t"]), "gold_delta": dict_to_delta(r["gold_delta"]),
                    "cur_keys": r["inputs"]["cores"][0]["keys"]}]
        with torch.no_grad():
            lb = L.proposal_loss_batched(po, b, records, weights)
            lp = L.proposal_loss(po, records[0]["gold_delta"], records[0]["cur_keys"], b, records[0]["g_t"], weights)
        assert torch.allclose(lb, lp, atol=1e-5), f"单样本批量化{lb} != 逐样本{lp}"
    check("批量化proposal单样本==逐样本", t_batched_single_equiv)

    def t_val_metric():
        enc = Encoder(vocab, d_model=48, n_layers=2); prop = P.Proposer(48); rank = R.Ranker(48)
        enc.eval(); prop.eval(); rank.eval()
        vm = val_metric(enc, prop, rank, str(CACHE), torch.device("cpu"))
        # 手动参考
        n = 0; recall = 0; hit1 = 0
        with torch.no_grad():
            for r in recs:
                b = B.collate([types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"])])
                eo = enc(b); ck = r["inputs"]["cores"][0]["keys"]
                cands = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in r["candidates"]]
                gi = next((i for i, c in enumerate(cands) if c.valid and c.sig == r["gold_next_sig"]), None)
                n += 1
                if gi is None:
                    continue
                recall += 1
                sc = rank(eo, [cands], [ck])[0]
                if sc.numel() and torch.argsort(sc, descending=True).tolist().index(gi) == 0:
                    hit1 += 1
        assert vm["val_samples"] == n, "val 样本数不符"
        assert abs(vm["val_proposal_recall"] - recall / n) < 1e-3, "val recall 不符"
        assert abs(vm["val_e2e_hit"]["1"] - hit1 / n) < 1e-3, "val e2e hit@1 不符"
        # 有 cand_feats 时批打分也必须复现手动参考；limit=0 与项目惯例一致，为不限制
        from mechgen.p3.precompute import write_records
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
            fast_recs = []
            for r in recs:
                r2 = dict(r)
                cc = [CachedCand(dict_to_delta(cd), v, sig) for cd, v, sig in r["candidates"]]
                r2["cand_feats"] = R.Ranker.cand_feats(cc, r["inputs"]["cores"][0]["keys"])
                fast_recs.append(r2)
            write_records(Path(d), fast_recs, 0)
            vf = val_metric(enc, prop, rank, d, torch.device("cpu"), limit=1000000)
            vz = val_metric(enc, prop, rank, d, torch.device("cpu"), limit=0)
            assert vf == vm, f"cand_feats 快速 val 与逐样本不一致: {vf} != {vm}"
            assert vz == vm, f"limit=0 应是不限制而非不评估: {vz} != {vm}"
    check("val_metric==手动参考+cand_feats批打分", t_val_metric)

    def t_resume_equiv():
        import shutil
        d1 = ROOT / "data" / "_audit_resume_a"; d2 = ROOT / "data" / "_audit_resume_b"
        for d in (d1, d2):
            if d.exists():
                shutil.rmtree(d)
        # 连续 4 epoch（T_max=4）
        train(str(CACHE), str(DATA), str(d1), epochs=4, batch_size=8, d_model=48, n_layers=2, seed=0, ckpt_every=1)
        # 同 T_max=4 跑到 ep1 存档，再续训到 4（真实续训：总 epochs 一致）
        train(str(CACHE), str(DATA), str(d2), epochs=4, batch_size=8, d_model=48, n_layers=2, seed=0, ckpt_every=1)
        train(str(CACHE), str(DATA), str(d2), epochs=4, batch_size=8, d_model=48, n_layers=2, seed=0,
              ckpt_every=1, resume=str(d2 / "ckpt_ep1.pt"))
        c1 = torch.load(d1 / "ckpt_ep3.pt", map_location="cpu", weights_only=False)
        c2 = torch.load(d2 / "ckpt_ep3.pt", map_location="cpu", weights_only=False)
        for k in ("enc", "prop", "rank"):
            for p1, p2 in zip(c1[k].values(), c2[k].values()):
                assert torch.allclose(p1, p2, atol=1e-5), f"续训 {k} 与连续不一致（lr调度状态未恢复?）"
        import json
        h1 = json.loads((d1 / "train_history.json").read_text(encoding="utf-8"))
        h2 = json.loads((d2 / "train_history.json").read_text(encoding="utf-8"))
        assert [h["epoch"] for h in h1] == [h["epoch"] for h in h2] == [0, 1, 2, 3], "续训丢失/重复 history"
        for a, b in zip(h1, h2):
            assert abs(a["loss"] - b["loss"]) < 1e-6, "续训 history loss 与连续不一致"
        shutil.rmtree(d1); shutil.rmtree(d2)
    check("续训==连续训练（含lr调度状态）", t_resume_equiv)

    def t_warm_start():
        import shutil, json
        ref = ROOT / "data" / "_audit_warm_ref"; out = ROOT / "data" / "_audit_warm_out"
        for d in (ref, out):
            if d.exists(): shutil.rmtree(d)
        train(str(CACHE), str(DATA), str(ref), epochs=1, batch_size=8, d_model=48, n_layers=2, seed=0)
        hist = train(str(CACHE), str(DATA), str(out), epochs=1, batch_size=8, d_model=48, n_layers=2, seed=1,
                     init_weights=str(ref / "ckpt_ep0.pt"))
        assert len(hist) == 1 and hist[0]["epoch"] == 0, "warm-start 错拿旧 epoch"
        ck = torch.load(out / "ckpt_ep0.pt", map_location="cpu", weights_only=False)
        assert ck["sched"]["T_max"] == 1, "warm-start 错续旧 lr scheduler"
        man = json.loads((out / "train_manifest.json").read_text(encoding="utf-8"))
        assert man["init_weights"].endswith("ckpt_ep0.pt")
        for d in (ref, out): shutil.rmtree(d)
    check("warm-start仅权重且epoch/lr重开", t_warm_start)

    def t_stream_batches():
        from mechgen.p3.precompute import write_records
        from mechgen.p3.train_batched import iter_batches_stream
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
            write_records(Path(d), [{"id": i, "chain_id": "c", "step": i, "kind": "original"} for i in range(37)], 0)
            def ids(seed):
                return [r["id"] for b in iter_batches_stream(Path(d), 8, seed, 5) for r in b]
            a, b, c = ids(77), ids(77), ids(78)
            assert a == b, "同 seed 流式 shuffle 不确定"
            assert a != c, "不同 epoch 顺序不变"
            assert sorted(a) == list(range(37)) and len(set(a)) == 37, "样本重复/遗漏"
        try:
            train(str(CACHE), str(DATA), str(ROOT / ".tmp" / "_audit_preload_conflict"),
                  epochs=0, batch_size=8, d_model=48, n_layers=2, preload=True, shuffle_buffer=8)
            raise AssertionError("preload/buffer 冲突未拒绝")
        except ValueError as e:
            assert "互斥" in str(e)
    check("有界流式shuffle确定性/全覆盖/内存模式互斥", t_stream_batches)

    print("\n" + "=" * 56)
    print(f"{sum(v for _, v in checks)} 通过 / {sum(not v for _, v in checks)} 失败")
    print("=" * 56)
    return 0 if all(v for _, v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
