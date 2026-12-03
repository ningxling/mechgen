# -*- coding: utf-8 -*-
"""Lite-0 隔离对照：不训练新模型，用现有 Ranker 给完整 Δ 选择候选。

原始 beam + 电荷补全保持相同；区别仅为 completed 的排序器。
每次 execute/打分均计成本，不宣称前置候选免费。gold 只在所有生成之后用于评价。
"""
from __future__ import annotations
import argparse, collections, json, pickle, sys, time, types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B, candidate as K, propose as P, ranker as R
from mechgen.p3.beam_gpu import gpu_beam, generate_candidates_gpu
from mechgen.p3.encoder import Encoder
from mechgen.p3.precompute import read_cache
from probes.probe_p3_diverse_ab import _select_records, _sigs


def completed_deltas(edits, g_t, cur_keys, device, beam_width=128, max_actions=8):
    """按原生产 beam/charge completion 得到 raw-mean 排序的完整 Δ（唯一编辑键）。"""
    states, payloads = gpu_beam(edits, g_t, cur_keys, device, beam_width, max_actions)
    charge = {}
    for idx, (kind, payload) in enumerate(payloads):
        if kind == "atom":
            k, c, _r, _nh = payload
            charge.setdefault(c - g_t.atoms[k].charge, []).append((edits[idx][0], idx))
    completed = []
    for eids, sc, cs in states:
        if cs == 0:
            completed.append((eids, sc))
        else:
            for s, idx in charge.get(-cs, [])[:3]:
                if idx not in eids:
                    completed.append((tuple(sorted(eids + (idx,))), sc + s))
    completed.sort(key=lambda x: -(x[1] / max(len(x[0]), 1)))
    out = []; seen = set()
    for eids, _sc in completed:
        ae, be, csum = [], [], 0
        for idx in eids:
            kind, payload = payloads[idx]
            if kind == "atom":
                k, c, r, nh = payload
                csum += c - g_t.atoms[k].charge
                ae.append((k, c, r, nh))
            else:
                be.append(payload)
        if csum:
            continue
        key = (tuple(sorted(ae)), tuple(sorted((min(i, j), max(i, j), o) for i, j, o in be)))
        if key in seen:
            continue
        seen.add(key)
        out.append((float(_sc / max(len(eids), 1)), K.assemble_delta(ae, be)))
    return out


def mean_pool(completed, g_t, max_pool=128):
    """生产 completed 顺序与执行顺序的显式复刻；供 native 对照断言。"""
    cands = []; applies = 0
    for _mean, d in completed:
        c = K.execute_candidate(g_t, d); applies += 1
        if c.valid:
            cands.append(c)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands), applies


def ranker_pool(eo, ranker, completed, g_t, cur_keys, max_pool=128, score_limit=0):
    """同一 completed 列表改用现有 Ranker 选择；apply 数单独统计。"""
    scored_source = completed if score_limit <= 0 else completed[:score_limit]
    scored = [(mean, K.execute_candidate(g_t, d)) for mean, d in scored_source]
    valid_pairs = [(mean, c) for mean, c in scored if c.valid and c.next_state is not None]
    if not valid_pairs:
        return [], len(scored)
    scores = ranker(eo, [[c for _mean, c in valid_pairs]], [cur_keys])[0].detach().cpu()
    # 原 ranker 分数 + raw mean 仅用于极小的同分确定性 tie-break；gold 不参与
    ranked = [(float(scores[i]), c, mean)
              for i, (mean, c) in enumerate(valid_pairs)]
    ranked.sort(key=lambda x: (-x[0], -x[2]))
    return K.dedup_candidates([c for _s, c, _m in ranked[:max_pool]]), len(scored)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data/p3_cache_val_ep28_b128p128"))
    ap.add_argument("--ckpt", default=str(ROOT / "data/p3_full128_results/ckpt_ep0.pt"))
    ap.add_argument("--vocab-weights", default=str(ROOT / ".tmp/vocab_weights.pkl"))
    ap.add_argument("--out", default=str(ROOT / "probes/p3_lite0_results.json"))
    ap.add_argument("--cache-size", type=int, default=41745)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--repeat-audit", type=int, default=8)
    ap.add_argument("--score-limit", type=int, default=0, help="Lite-0实际打分/执行completed上限；0=全部（成本显式报告）")
    a = ap.parse_args(argv)
    recs, sample = _select_records(Path(a.cache), a.cache_size, a.limit, 51, 0)
    with open(a.vocab_weights, "rb") as f:
        vocab = pickle.load(f)["vocab"]
    enc = Encoder(vocab, d_model=128, n_layers=4); prop = P.Proposer(128); rank = R.Ranker(128)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
    enc.eval(); prop.eval(); rank.eval()
    counters = collections.Counter(); rows = []; native_checks = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for sample_i, (idx, rec) in enumerate(recs):
            g = dict_to_graph(rec["g_t"]); ck_keys = rec["inputs"]["cores"][0]["keys"]
            b = B.collate([types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])])
            eo = enc(b); po = prop(eo, b)
            native = generate_candidates_gpu(po, b, g, ck_keys, device="cpu")
            edits = P._collect_edits(po, b, g, ck_keys, top_edits=96)
            completed = completed_deltas(edits, g, ck_keys, torch.device("cpu"))
            mp, baseline_applies = mean_pool(completed, g)
            lp, lite_applies = ranker_pool(eo, rank, completed, g, ck_keys, score_limit=a.score_limit)
            if sample_i < a.repeat_audit:
                assert len(native) == len(mp) and _sigs(native) == _sigs(mp), "私有 mean pool 与 native 不一致"
                native_checks.append(idx)
            assert len(mp) <= 128 and len(lp) <= 128
            assert all(c.valid and c.next_state is not None for c in lp)
            assert len({c.next_state.signature() for c in lp}) == len(lp)
            nh = int(rec["gold_next_sig"] in _sigs(native))
            lh = int(rec["gold_next_sig"] in _sigs(lp))
            counters["native_hit"] += nh; counters["lite0_hit"] += lh
            counters["native_gain"] += int(nh and not lh); counters["lite0_gain"] += int(lh and not nh)
            counters["native_step0_n"] += int(rec["step"] == 0)
            counters["native_step0_hit"] += nh and rec["step"] == 0
            counters["lite0_step0_hit"] += lh and rec["step"] == 0
            counters["native_candidates"] += len(native); counters["lite0_candidates"] += len(lp)
            counters["scored_completed"] += lite_applies
            counters["completed_available"] += len(completed)
            counters["apply_baseline"] += baseline_applies
            counters["apply_lite0"] += lite_applies
            rows.append({"chain_id": rec["chain_id"], "step": rec["step"],
                         "native_hit": nh, "lite0_hit": lh, "n_completed": len(completed),
                         "n_scored": lite_applies,
                         "apply_baseline": baseline_applies, "apply_lite0": lite_applies,
                         "native_n": len(native), "lite0_n": len(lp)})
            if len(rows) % 16 == 0:
                print(f"  {len(rows)}/{len(recs)}", dict(counters), flush=True)
    n = len(rows); step0_n = counters["native_step0_n"]
    result = {"sample": sample, "ckpt": a.ckpt,
              "counts": dict(counters),
              "coverage": {"native": round(counters["native_hit"] / n, 4),
                           "lite0": round(counters["lite0_hit"] / n, 4),
                           "lite0_minus_native_pp": round(100 * (counters["lite0_hit"] - counters["native_hit"]) / n, 3)},
              "step0": {"n": step0_n,
                        "native": round(counters["native_step0_hit"] / max(step0_n, 1), 4),
                        "lite0": round(counters["lite0_step0_hit"] / max(step0_n, 1), 4)},
              "avg_candidates": {"native": round(counters["native_candidates"] / n, 1),
                                 "lite0": round(counters["lite0_candidates"] / n, 1)},
              "score_limit": a.score_limit,
              "avg_completed_available_per_step": round(counters["completed_available"] / n, 1),
              "avg_scored_completed_per_step": round(counters["scored_completed"] / n, 1),
              "avg_apply_checked_per_step": {"baseline": round(counters["apply_baseline"] / n, 1),
                                               "lite0": round(counters["apply_lite0"] / n, 1)},
              "native_equivalence_checks": len(native_checks),
              "seconds": round(time.perf_counter() - t0, 1), "records": rows}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("sample", "records")}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
