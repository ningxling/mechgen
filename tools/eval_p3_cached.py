# -*- coding: utf-8 -*-
"""缓存模型全量 clean 评估：val_metric 对照 + 分层 proposal/e2e hit@k。
不注入 gold，不重新生成候选；缓存来自固定 ckpt clean 预计算。
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time, types
from typing import Any, Dict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.schema import dict_to_delta, dict_to_graph
from mechgen.p3 import batching as B, ranker as R, propose as P
from mechgen.p3.encoder import Encoder
from mechgen.p3.train_batched import val_metric, CachedCand, iter_batches


def _model_metadata(cp: Path, ck: Dict[str, Any]):
    """优先正式manifest；中途ckpt缺manifest时仅从Encoder结构恢复，不猜默认值。"""
    path = cp.parent / "train_manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), "train_manifest"
    enc_state = ck.get("enc", {})
    try:
        d_model = int(enc_state["cross.norm.weight"].shape[0])
        assert int(enc_state["cross.attn.in_proj_weight"].shape[0]) == 3 * d_model
        ids = {int(key.split(".")[1]) for key in enc_state if key.startswith("layers.")}
        n_layers = max(ids) + 1
        assert d_model > 0 and n_layers > 0
    except Exception as e:
        raise ValueError(f"缺少 {path}，且无法从 checkpoint 的 Encoder 结构恢复模型尺寸") from e
    return {"d_model": d_model, "n_layers": n_layers}, "checkpoint_encoder_shapes"


class Agg:
    def __init__(self):
        self.n = self.recall = self.cand = 0
        self.hit = {k: 0 for k in (1, 5, 10)}
        self.rr = 0.0
    def add(self, gi, order, nc):
        self.n += 1; self.cand += nc
        if gi is None:
            return
        self.recall += 1
        gr = order.index(gi) + 1; self.rr += 1.0 / gr
        for k in self.hit:
            self.hit[k] += int(gr <= k)
    def out(self):
        return {"samples": self.n, "proposal_recall": round(self.recall / max(self.n, 1), 4),
                "e2e_hit": {str(k): round(v / max(self.n, 1), 4) for k, v in self.hit.items()},
                "mrr": round(self.rr / max(self.n, 1), 4), "avg_candidates": round(self.cand / max(self.n, 1), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab-weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--ks", default="1,5,10")
    ap.add_argument("--crosscheck", action="store_true", help="额外调用旧val_metric逐项复核；默认单遍评估")
    ap.add_argument("--limit", type=int, default=0, help="正数限制步数，0=全量")
    args = ap.parse_args(argv)
    cp = Path(args.ckpt)
    with open(args.vocab_weights, "rb") as f:
        vw = pickle.load(f)
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    man, metadata_source = _model_metadata(cp, ck)
    dev = torch.device(args.device)
    enc = Encoder(vw["vocab"], d_model=man["d_model"], n_layers=man["n_layers"]).to(dev)
    prop = P.Proposer(man["d_model"]).to(dev); rank = R.Ranker(man["d_model"]).to(dev)
    enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
    enc.eval(); prop.eval(); rank.eval()
    t0 = time.time()
    overall = val_metric(enc, prop, rank, args.cache, dev, limit=args.limit) if args.crosscheck else None
    groups = {}
    def agg(field, value):
        key = field + "=" + str(value)
        if key not in groups:
            groups[key] = Agg()
        return groups[key]
    n = 0
    with torch.no_grad():
        for batch in iter_batches(Path(args.cache), 32):
            samples = [types.SimpleNamespace(inputs=r["inputs"], kind=r["kind"]) for r in batch]
            b = B.collate(samples); b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            eo = enc(b)
            feats = [r["cand_feats"] for r in batch]
            scores_batch = rank.forward_batched(eo, feats)
            for s, rec in enumerate(batch):
                if args.limit > 0 and n >= args.limit:
                    break
                cands = rec["candidates"]
                gi = next((i for i, (_cd, valid, sig) in enumerate(cands)
                           if valid and sig is not None and sig == rec["gold_next_sig"]), None)
                order = torch.argsort(scores_batch[s], descending=True).tolist() if scores_batch[s].numel() else []
                gd = rec["gold_delta"]; na = len(gd.get("atom") or []); nb = len(gd.get("bond") or [])
                ns = na + nb
                g = dict_to_graph(rec["g_t"])
                new_bond = any(not g.bonds.get((i, j), g.bonds.get((j, i), 0)) for i, j, _o in gd.get("bond", []))
                items = [("all", "all"), ("step", "0" if int(rec["step"]) == 0 else ">0"),
                         ("kind", rec["kind"]), ("delta_size", str(ns) if ns <= 8 else ">8"),
                         ("bond_changes", str(nb) if nb <= 4 else ">4"),
                         ("new_bond", "yes" if new_bond else "no"),
                         ("stereo_gold", "yes" if gd.get("stereo") or gd.get("chiral") else "no"),
                         ("candidate_count", "1-32" if len(cands) <= 32 else "33-64" if len(cands) <= 64
                          else "65-96" if len(cands) <= 96 else "97-128")]
                for field, value in items:
                    agg(field, value).add(gi, order, len(cands))
                n += 1
                if n % 2000 == 0:
                    print(f"  分层评估 {n} 步 {time.time()-t0:.0f}s", flush=True)
    strat = {k: v.out() for k, v in groups.items()}
    if "all=all" not in strat:
        raise ValueError(f"评估缓存为空或 limit 没有有效样本: {args.cache} (limit={args.limit})")
    if overall is None:
        a = strat["all=all"]
        overall = {"val_samples": a["samples"], "val_proposal_recall": a["proposal_recall"],
                   "val_e2e_hit": a["e2e_hit"]}
    if strat["all=all"]["samples"] != overall["val_samples"]:
        raise AssertionError(f"总体计数不一致 {strat['all=all']} != {overall}")
    if strat["all=all"]["proposal_recall"] != overall["val_proposal_recall"] or strat["all=all"]["e2e_hit"] != overall["val_e2e_hit"]:
        raise AssertionError(f"总体指标不一致 {strat['all=all']} != {overall}")
    result = {"cache": args.cache, "ckpt": args.ckpt, "overall": overall,
              "stratified": {k: v for k, v in strat.items() if k != "all=all"},
              "seconds": round(time.time() - t0, 1),
              "single_pass_metrics": not args.crosscheck, "eval_limit": args.limit,
              "model_metadata": {"d_model": man["d_model"], "n_layers": man["n_layers"],
                                 "source": metadata_source}}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({"overall": overall, "seconds": result["seconds"], "out": args.out}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
