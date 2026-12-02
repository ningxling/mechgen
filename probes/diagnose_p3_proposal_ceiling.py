# -*- coding: utf-8 -*-
"""候选召回分解：raw edit 覆盖、top-edits 截断、beam/pool 截断。

只把 gold 用作诊断答案，不注入生成。输入为已缓存样本 + 同一份参考 ckpt。
"""
from __future__ import annotations
import argparse, json, pickle, sys, time, types
from collections import Counter
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import batching as B, propose as P
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache


def norm_edit(kind, payload):
    if kind == "atom":
        k, c, r, nh = payload
        return kind, (str(k), int(c), int(r), int(nh))
    i, j, o = payload
    return kind, (min(str(i), str(j)), max(str(i), str(j)), int(o))


def gold_edits(gd):
    return {norm_edit("atom", x) for x in gd.atom_changes} | {norm_edit("bond", x) for x in gd.bond_changes}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab-weights", required=True)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d-model", type=int, default=48)
    ap.add_argument("--n-layers", type=int, default=2)
    a = ap.parse_args(argv)
    with open(a.vocab_weights, "rb") as f:
        vw = pickle.load(f)
    dev = torch.device(a.device)
    enc = Encoder(vw["vocab"], d_model=a.d_model, n_layers=a.n_layers).to(dev)
    prop = P.Proposer(a.d_model).to(dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"])
    enc.eval(); prop.eval()
    cats = Counter(); ranks = Counter(); missing = Counter(); rank_values = []
    examples = []; t0 = time.time(); n = 0
    with torch.no_grad():
        for rec in read_cache(Path(a.cache)):
            g_t = dict_to_graph(rec["g_t"]); gd = dict_to_delta(rec["gold_delta"])
            cur_keys = rec["inputs"]["cores"][0]["keys"]
            sample = types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])
            b = B.collate([sample]); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            po = prop(enc(b), b)
            raw = P._collect_edits(po, b, g_t, cur_keys, top_edits=10 ** 9)
            rmap = {norm_edit(kind, payload): i + 1 for i, (_s, kind, payload) in enumerate(raw)}
            need = gold_edits(gd)
            miss = sorted(need - set(rmap))
            cached_hit = any(v and sig == rec["gold_next_sig"] for _cd, v, sig in rec["candidates"])
            if miss:
                cats["raw_missing"] += 1
                for kind, payload in miss:
                    missing[kind] += 1
                    if kind == "bond":
                        i, j, _o = payload
                        missing["new_bond" if not g_t.bonds.get((i, j), g_t.bonds.get((j, i), 0)) else "existing_bond"] += 1
                if len(examples) < 12:
                    examples.append({"chain_id": rec["chain_id"], "step": rec["step"], "case": "raw_missing",
                                     "missing": [{"kind": k, "payload": p} for k, p in miss[:6]],
                                     "raw_edits": len(raw), "cached_hit": cached_hit})
            else:
                need_ranks = [rmap[e] for e in need]
                req = max(need_ranks, default=0); rank_values.append(req)
                cats["raw_covered"] += 1
                if req > 96:
                    cats["top96_truncated"] += 1
                elif not cached_hit:
                    cats["within_top96_but_cached_miss"] += 1
                    if len(examples) < 12:
                        examples.append({"chain_id": rec["chain_id"], "step": rec["step"],
                                         "case": "beam_or_pool", "required_top_edits": req,
                                         "gold_size": len(need), "cached_hit": cached_hit})
                for r in need_ranks:
                    ranks["<=16" if r <= 16 else "<=32" if r <= 32 else "<=48" if r <= 48 else
                           "<=96" if r <= 96 else "<=192" if r <= 192 else "<=384" if r <= 384 else ">384"] += 1
            cats["cached_hit"] += int(cached_hit)
            n += 1
            if n % 100 == 0:
                print(f"  {n} 步 {time.time()-t0:.0f}s", flush=True)
            if a.limit and n >= a.limit:
                break
    rank_values.sort()
    result = {"steps": n, "seconds": round(time.time() - t0, 1), "categories": dict(cats),
              "gold_edit_raw_rank": dict(ranks), "missing_edit_types": dict(missing),
              "required_top_edits_percentiles": {str(p): rank_values[min(len(rank_values)-1, int(len(rank_values)*p/100))] if rank_values else None
                                                 for p in (50, 75, 90, 95, 99)},
              "examples": examples}
    out = Path(a.out); out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
