# -*- coding: utf-8 -*-
"""Coverage 失败成本分解：raw edits → top-edit → beam completed → final pool。
gold 仅用于事后诊断；正式 hit 用独立 generate_candidates_gpu 结果核对。
"""
from __future__ import annotations
import argparse, collections, gc, json, pickle, sys, time, types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph, dict_to_delta
from mechgen.p3 import batching as B, propose as P
from mechgen.p3.beam_gpu import gpu_beam, generate_candidates_gpu
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from probes.diagnose_p3_proposal_ceiling import norm_edit, gold_edits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab-weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--d-model", type=int, default=128); ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=819); ap.add_argument("--stride", type=int, default=51)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--max-pool", type=int, default=128)
    a = ap.parse_args(argv)
    recs = []
    for i, r in enumerate(read_cache(Path(a.cache))):
        if i < a.start or (i - a.start) % a.stride:
            continue
        recs.append(r)
        if len(recs) >= a.limit:
            break
    with open(a.vocab_weights, "rb") as f:
        vocab = pickle.load(f)["vocab"]
    dev = torch.device("cpu")
    enc = Encoder(vocab, d_model=a.d_model, n_layers=a.n_layers).to(dev)
    prop = P.Proposer(a.d_model).to(dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"])
    enc.eval(); prop.eval()
    cats = collections.Counter(); ranks = []; unsupported = collections.Counter(); examples = []
    t0 = time.time()
    with torch.no_grad():
        for n, rec in enumerate(recs):
            g_t = dict_to_graph(rec["g_t"]); gd = dict_to_delta(rec["gold_delta"])
            cur_keys = rec["inputs"]["cores"][0]["keys"]
            b = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
            eo = enc(b); po = prop(eo, b)
            cands = generate_candidates_gpu(po, b, g_t, cur_keys, beam_width=128, max_actions=8,
                                            top_edits=96, max_pool=a.max_pool, device="cpu")
            actual_hit = any(c.valid and c.next_state is not None and
                             c.next_state.signature() == rec["gold_next_sig"] for c in cands)
            gd_dict = rec["gold_delta"]
            uns = [field for field in ("add", "del", "chiral", "iso", "stereo", "dir") if gd_dict.get(field)]
            for u in uns:
                unsupported[u] += 1
            need = gold_edits(gd)
            raw = P._collect_edits(po, b, g_t, cur_keys, top_edits=10**9)
            rmap = {norm_edit(kind, payload): i + 1 for i, (_s, kind, payload) in enumerate(raw)}
            miss = sorted(need - set(rmap))
            grank = None
            if not miss:
                ranks.append(max(rmap[e] for e in need))
                edits = P._collect_edits(po, b, g_t, cur_keys, top_edits=96)
                emap = {norm_edit(kind, payload): i for i, (_s, kind, payload) in enumerate(edits)}
                if need.issubset(emap):
                    gold_ids = {emap[e] for e in need}
                    states, payloads = gpu_beam(edits, g_t, cur_keys, dev, beam_width=128, max_actions=8)
                    comp_charge = {}
                    for idx, (kind, payload) in enumerate(payloads):
                        if kind == "atom":
                            k, c, _r, _nh = payload
                            comp_charge.setdefault(c - g_t.atoms[k].charge, []).append((edits[idx][0], idx))
                    completed = []
                    for eids, score, csum in states:
                        if csum == 0:
                            completed.append((eids, score))
                        else:
                            for score_add, idx in comp_charge.get(-csum, [])[:3]:
                                if idx not in eids:
                                    completed.append((tuple(sorted(eids + (idx,))), score + score_add))
                    completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))
                    grank = next((i + 1 for i, (eids, _sc) in enumerate(completed) if set(eids) == gold_ids), None)
            gold_size = len(gd.atom_changes) + len(gd.bond_changes)
            if actual_hit:
                case = "final_pool_hit"
            elif uns:
                case = "unsupported_gold_action"
            elif gold_size > 8:
                case = "over_max_actions"
            elif miss:
                case = "raw_missing_new_bond" if any(kind == "bond" and not g_t.bonds.get((p[0], p[1]), g_t.bonds.get((p[1], p[0]), 0))
                                                    for kind, p in miss) else "raw_missing_other"
            elif any(rmap[e] > 96 for e in need):
                case = "top96_truncated"
            elif grank is None and not actual_hit:
                case = "beam_pruned_before_completed"
            elif grank is not None and grank > a.max_pool and not actual_hit:
                case = "final_pool_cut"
            elif (grank is not None and grank <= a.max_pool) == actual_hit:
                case = "final_pool_hit" if actual_hit else "unexpected_post_completion_miss"
            else:
                case = "trace_apply_dedup_mismatch"
            cats[case] += 1
            if case not in ("final_pool_hit",) and len(examples) < 12:
                examples.append({"chain_id": rec["chain_id"], "step": rec["step"], "case": case,
                                 "gold_size": gold_size, "completed_rank": grank, "actual_hit": actual_hit})
            if (n + 1) % 128 == 0:
                print(f"  {n+1}/{len(recs)} {time.time()-t0:.0f}s {dict(cats)}", flush=True)
    ranks.sort()
    result = {"ckpt": a.ckpt, "cache": a.cache, "n": len(recs), "stride": a.stride,
              "beam": 128, "top_edits": 96, "max_pool": a.max_pool, "max_actions": 8,
              "categories": dict(cats), "unsupported_gold_fields": dict(unsupported),
              "required_top_edit_percentiles": {str(p): ranks[min(len(ranks)-1, int(len(ranks)*p/100))] if ranks else None
                                                for p in (50, 75, 90, 95, 99)},
              "seconds": round(time.time()-t0, 1), "examples": examples}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, ensure_ascii=False, indent=2))
    gc.collect()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
