# -*- coding: utf-8 -*-
"""小样本候选参数实验：pool/beam/top_edits/pair_center 分变量召回与成本。
gold 仅用于评估；所有候选仍由模型 logits + beam + apply_checked 产生。
"""
from __future__ import annotations
import argparse, gc, json, pickle, sys, time, types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, propose as P
from mechgen.p3.beam_gpu import generate_candidates_gpu
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache

VARIANTS = [
    {"name": "base_b128_p128_e96_c16", "beam": 128, "pool": 128, "edits": 96, "center": 16, "pairs": 120},
    {"name": "pool_b128_p512_e96_c16", "beam": 128, "pool": 512, "edits": 96, "center": 16, "pairs": 120},
    {"name": "beam_b512_p512_e96_c16", "beam": 512, "pool": 512, "edits": 96, "center": 16, "pairs": 120},
    {"name": "wide_b512_p512_e192_c16", "beam": 512, "pool": 512, "edits": 192, "center": 16, "pairs": 120},
    {"name": "pair_b512_p512_e192_c32", "beam": 512, "pool": 512, "edits": 192, "center": 32, "pairs": 496},
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab-weights", required=True)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--stride", type=int, default=1, help="每隔N步取一个，用于跨分片无偏诊断")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d-model", type=int, default=48)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="只跑名称含此子串的变体")
    a = ap.parse_args(argv)
    recs = []
    for i, r in enumerate(read_cache(Path(a.cache))):
        if i < a.start or (i - a.start) % a.stride:
            continue
        recs.append(r)
        if len(recs) >= a.limit:
            break
    if not recs:
        raise ValueError("stride/start 选出空样本集")
    cached_hit = [any(valid and sig == r["gold_next_sig"] for _d, valid, sig in r["candidates"]) for r in recs]
    step0_mask = [int(r["step"]) == 0 for r in recs]
    cached_metrics = {"recall": round(sum(cached_hit) / len(recs), 4),
                      "step0_recall": round(sum(h for h, m in zip(cached_hit, step0_mask) if h and m) / max(sum(step0_mask), 1), 4),
                      "n": len(recs), "step0_n": sum(step0_mask), "stride": a.stride, "start": a.start}
    with open(a.vocab_weights, "rb") as f:
        vw = pickle.load(f)
    dev = torch.device(a.device)
    enc = Encoder(vw["vocab"], d_model=a.d_model, n_layers=a.n_layers).to(dev)
    prop = P.Proposer(a.d_model).to(dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"])
    enc.eval(); prop.eval()
    results = []
    with torch.no_grad():
        for v in VARIANTS:
            if a.only and a.only not in v["name"]:
                continue
            prop.n_center = v["center"]; prop.top_pairs = v["pairs"]
            hit = 0; nc = 0; hit0 = 0; n0 = 0; cached_jac = []
            t0 = time.time()
            for i, rec in enumerate(recs):
                g_t = dict_to_graph(rec["g_t"]); cur_keys = rec["inputs"]["cores"][0]["keys"]
                b = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
                b = {k: (x.to(dev) if torch.is_tensor(x) else x) for k, x in b.items()}
                po = prop(enc(b), b)
                cands = generate_candidates_gpu(po, b, g_t, cur_keys, beam_width=v["beam"],
                                                max_actions=8, top_edits=v["edits"], max_pool=v["pool"],
                                                device=a.device)
                sigs = [c.next_state.signature() for c in cands if c.valid and c.next_state is not None]
                assert len(sigs) == len(set(sigs)), "候选 next-state 未去重"
                ok = rec["gold_next_sig"] in sigs
                hit += int(ok); nc += len(cands)
                if int(rec["step"]) == 0:
                    n0 += 1; hit0 += int(ok)
                if v["name"].startswith("base"):
                    old = {sig for _cd, valid, sig in rec["candidates"] if valid and sig is not None}
                    new = set(sigs)
                    cached_jac.append(len(old & new) / max(len(old | new), 1))
                if (i + 1) % 32 == 0:
                    print(f"  {v['name']} {i+1}/{len(recs)} hit={hit} {time.time()-t0:.0f}s", flush=True)
            row = dict(v)
            row.update({"cached_reference": cached_metrics, "n": len(recs), "recall": round(hit / len(recs), 4),
                        "step0_recall": round(hit0 / max(n0, 1), 4), "step0_n": n0,
                        "avg_candidates": round(nc / len(recs), 1),
                        "seconds": round(time.time() - t0, 1),
                        "ms_per_step": round((time.time() - t0) * 1000 / len(recs), 1)})
            if cached_jac:
                row["cached_jaccard"] = round(sum(cached_jac) / len(cached_jac), 4)
            results.append(row)
            print("RESULT", json.dumps(row, ensure_ascii=False), flush=True)
            gc.collect()
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
