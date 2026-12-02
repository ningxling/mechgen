# -*- coding: utf-8 -*-
"""Oracle 诊断：追踪 gold 编辑子集在 GPU beam 各深度的存活与 completed 排名。
不训练、不注入主候选池；gold 只作事后标尺。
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
from mechgen.p3.beam_gpu import gpu_beam
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from probes.diagnose_p3_proposal_ceiling import norm_edit, gold_edits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab-weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=128); ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4); ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    with open(a.vocab_weights, "rb") as f: vw = pickle.load(f)
    dev = torch.device(a.device)
    enc = Encoder(vw["vocab"], d_model=a.d_model, n_layers=a.n_layers).to(dev)
    prop = P.Proposer(a.d_model).to(dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); enc.eval(); prop.eval()
    cats = Counter(); completed_ranks = []; examples = []; t0 = time.time(); n = 0
    with torch.no_grad():
        for rec in read_cache(Path(a.cache)):
            cached_hit = any(v and sig == rec["gold_next_sig"] for _cd, v, sig in rec["candidates"])
            g_t = dict_to_graph(rec["g_t"]); gd = dict_to_delta(rec["gold_delta"])
            cur_keys = rec["inputs"]["cores"][0]["keys"]
            b = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
            b = {k: (x.to(dev) if torch.is_tensor(x) else x) for k, x in b.items()}
            po = prop(enc(b), b)
            edits = P._collect_edits(po, b, g_t, cur_keys, top_edits=96)
            if not edits:
                cats["no_edits"] += 1; continue
            emap = {norm_edit(kind, payload): i for i, (_s, kind, payload) in enumerate(edits)}
            need = gold_edits(gd)
            if not need.issubset(emap):
                cats["top96_missing"] += 1
                n += 1
                if n >= a.limit: break
                continue
            gold_ids = {emap[e] for e in need}
            states, payloads = gpu_beam(edits, g_t, cur_keys, dev, beam_width=128, max_actions=8)
            survived = 0
            for depth in range(1, len(gold_ids) + 1):
                ok = any(len(eids) == depth and set(eids).issubset(gold_ids) for eids, _sc, _cs in states)
                if ok: survived = depth
                else: break
            cats[f"survive_depth_{survived}"] += 1
            charge_by_delta = {}
            for idx, (kind, payload) in enumerate(payloads):
                if kind == "atom":
                    k, c, _r, _nh = payload
                    dl = c - g_t.atoms[k].charge
                    charge_by_delta.setdefault(dl, []).append((edits[idx][0], idx))
            completed = []
            for eids, sc, cs in states:
                if cs == 0:
                    completed.append((eids, sc))
                else:
                    for s, idx in charge_by_delta.get(-cs, [])[:3]:
                        if idx not in eids:
                            completed.append((tuple(sorted(set(eids) | {idx})), sc + s))
            completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))
            grank = next((i + 1 for i, (eids, _sc) in enumerate(completed) if set(eids) == gold_ids), None)
            if grank is not None:
                cats["gold_in_completed"] += 1; completed_ranks.append(grank)
                cats["completed_rank<=128" if grank <= 128 else "completed_rank>128"] += 1
            elif not cached_hit:
                cats["absent_completed_cached_miss"] += 1
                if len(examples) < 10:
                    examples.append({"chain_id": rec["chain_id"], "step": rec["step"],
                                     "gold_size": len(gold_ids), "survived": survived,
                                     "edit_ids": sorted(gold_ids)})
            n += 1
            if n % 32 == 0: print(f"  {n} {time.time()-t0:.0f}s", flush=True)
            if n >= a.limit: break
    completed_ranks.sort()
    result = {"steps": n, "seconds": round(time.time()-t0, 1), "categories": dict(cats),
              "completed_rank_percentiles": ({str(p): completed_ranks[min(len(completed_ranks)-1, int(len(completed_ranks)*p/100))]
                                               for p in (50, 75, 90, 95)} if completed_ranks else {}),
              "examples": examples}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__": raise SystemExit(main())
