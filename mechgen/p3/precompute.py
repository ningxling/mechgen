# -*- coding: utf-8 -*-
"""P3 候选预计算管线：离线缓存输入张量+合法候选池+金标（RDKit 只跑一次）。

候选合法性与模型无关 → 用参考模型生成池一次缓存；训练读缓存纯 torch（GPU 快）。
缓存记录：inputs(张量) + g_t + gold_delta + gold_next_sig + candidates[(delta,valid,next_sig)]。
multiprocessing 并行（CPU 多核），流式写盘有界内存。
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mechgen.core as C
from mechgen.p2.schema import graph_to_dict, delta_to_dict
from mechgen.p3 import batching as B, propose as P
from mechgen.p3.encoder import Encoder
from mechgen.p3.train import fit_vocab, iter_samples

_G = {}


def _shard_path(out: Path, idx: int) -> Path:
    return out / f"cache-{idx:05d}.pkl.zst"


def write_records(out: Path, records: List[Dict], idx: int):
    """原子写分片：中断只留下旧完整分片或临时文件，绝不露出半写 cache。"""
    import os
    import zstandard as zstd
    cctx = zstd.ZstdCompressor(level=3)
    final = _shard_path(out, idx)
    tmp = out / f".{final.name}.tmp"
    with open(tmp, "wb") as f:
        with cctx.stream_writer(f, closefd=False) as w:
            for r in records:
                pickle.dump(r, w, protocol=4)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, final)


def _cache_identity(rec: Dict) -> tuple:
    return (rec["chain_id"], int(rec["step"]), rec.get("kind", "original"))


def _resume_cache_state(out: Path):
    """读取已完成样本身份与下一分片号；重复/坏分片显式失败，不静默丢数据。"""
    done = set(); n_seen = 0; next_idx = 0
    files = sorted(list(out.glob("cache-*.pkl.zst")) + list(out.glob("cache-*.pkl.gz")))
    for p in files:
        next_idx = max(next_idx, int(p.name.split("-")[1].split(".")[0]) + 1)
    for rec in read_cache(out):
        key = _cache_identity(rec)
        if key in done:
            raise ValueError(f"缓存样本重复，不能安全续算: {key}")
        done.add(key); n_seen += 1
    return done, n_seen, next_idx


def read_cache(out: Path) -> Iterator[Dict]:
    """读缓存分片，支持 .pkl.zst（zstandard）与 .pkl.gz（标准库 gzip，节点无 zstd 时用）。"""
    import gzip
    zst_files = sorted(out.glob("cache-*.pkl.zst"))
    gz_files = sorted(out.glob("cache-*.pkl.gz"))
    if zst_files:
        import zstandard as zstd
        dctx = zstd.ZstdDecompressor()
        for p in zst_files:
            with open(p, "rb") as f:
                with dctx.stream_reader(f) as r:
                    while True:
                        try:
                            yield pickle.load(r)
                        except EOFError:
                            break
    for p in gz_files:
        with gzip.open(p, "rb") as r:
            while True:
                try:
                    yield pickle.load(r)
                except EOFError:
                    break


def _init_worker(ckpt: str, data_dir: str, beam: str = "python", device: str = "cpu",
                 beam_width: int = 128, max_pool: int = 128, top_edits: int = 96,
                 n_center: int = 16, top_pairs: int = 120):
    import torch
    from mechgen.p3.evaluate import load_model
    enc, prop, rank, vocab = load_model(Path(ckpt), data_dir)
    prop.n_center = n_center; prop.top_pairs = top_pairs
    _G["enc"] = enc; _G["prop"] = prop; _G["vocab"] = vocab
    _G["beam"] = beam; _G["device"] = device
    _G["beam_width"] = beam_width; _G["max_pool"] = max_pool; _G["top_edits"] = top_edits


def _worker_fn(item):
    sample, g_t = item
    enc = _G["enc"]; prop = _G["prop"]
    b = B.collate([sample])
    eo = enc(b); po = prop(eo, b)
    ck = sample.inputs["cores"][0]["keys"]
    kw = dict(beam_width=_G.get("beam_width", 128), max_actions=8,
              top_edits=_G.get("top_edits", 96), max_pool=_G.get("max_pool", 128))
    if _G.get("beam") == "gpu":
        from mechgen.p3.beam_gpu import generate_candidates_gpu
        cands = generate_candidates_gpu(po, b, g_t, ck, device=_G.get("device", "cpu"), **kw)
    else:
        cands = P.generate_candidates(po, b, g_t, ck, **kw)
    from mechgen.p3.losses import precompute_targets
    from mechgen.p3.ranker import Ranker
    targets = precompute_targets(g_t, sample.gold_delta, ck)
    cand_feats = Ranker.cand_feats(cands, ck)
    return {
        "chain_id": sample.chain_id, "step": sample.step, "kind": sample.kind,
        "inputs": sample.inputs,
        "g_t": graph_to_dict(g_t),
        "gold_delta": delta_to_dict(sample.gold_delta),
        "gold_next_sig": sample.gold_next.signature() if sample.gold_next else None,
        "targets": targets,
        "cand_feats": cand_feats,
        "candidates": [(delta_to_dict(c.delta), bool(c.valid),
                        c.next_state.signature() if c.next_state else None)
                       for c in cands],
    }


def precompute(data_dir: str, out_dir: str, ckpt: str, split: str = "train",
               limit_chains: int = 0, workers: int = 1, shard_size: int = 2000,
               sample_chains: int = 0, seed: int = 0, beam: str = "python", device: str = "cpu",
               beam_width: int = 128, max_pool: int = 128, top_edits: int = 96,
               n_center: int = 16, top_pairs: int = 120, resume_cache: bool = False):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    # 特征词表必须与 load_model/训练同源：始终拟合 train，不能按 val/test 重排索引
    vocab = fit_vocab(data_dir, "train")
    t0 = time.time(); n = 0; buf = []; idx = 0; resumed_records = 0
    done = set()
    if resume_cache:
        done, resumed_records, idx = _resume_cache_state(out)
        print(f"续算缓存：已有 {resumed_records} 步，下一分片 {idx}", flush=True)
    raw_src = iter_samples(data_dir, split, vocab, limit_chains, sample_chains, seed)
    src = ((s, g) for s, g in raw_src
           if (s.chain_id, int(s.step), s.kind) not in done)
    gen_args = (beam_width, max_pool, top_edits, n_center, top_pairs)
    if workers > 1:
        with mp.Pool(workers, initializer=_init_worker, initargs=(ckpt, data_dir, beam, device) + gen_args) as pool:
            for rec in pool.imap_unordered(_worker_fn, src, chunksize=8):
                buf.append(rec); n += 1
                if len(buf) >= shard_size:
                    write_records(out, buf, idx); idx += 1; buf = []
                    print(f"  预计算 {resumed_records + n} 步 …", flush=True)
    else:
        _init_worker(ckpt, data_dir, beam, device, *gen_args)
        for item in src:
            buf.append(_worker_fn(item)); n += 1
            if len(buf) >= shard_size:
                write_records(out, buf, idx); idx += 1; buf = []
                print(f"  预计算 {n} 步 …", flush=True)
    if buf:
        write_records(out, buf, idx); idx += 1
    man = {"source": data_dir, "split": split, "ckpt": ckpt,
           "steps": resumed_records + n, "run_steps": n, "resumed_records": resumed_records,
           "shards": idx, "workers": workers, "sample_chains": sample_chains,
           "seed": seed, "beam": beam, "device": device, "seconds": round(time.time() - t0, 1),
           "beam_width": beam_width, "max_pool": max_pool, "top_edits": top_edits,
           "n_center": n_center, "top_pairs": top_pairs, "vocab_hash": vocab.content_hash()}
    man_path = out / "precompute_manifest.json"
    man_tmp = out / ".precompute_manifest.json.tmp"
    man_tmp.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    import os
    os.replace(man_tmp, man_path)
    print(f"预计算完成 {man['steps']} 步 {idx} 分片 用时{man['seconds']}s（本次新增 {n}）")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "flower_minimized_v1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "p3_cache_train"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit-chains", type=int, default=0)
    ap.add_argument("--sample-chains", type=int, default=0, help="链级随机抽样代表性子集")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--beam", default="python", choices=["python", "gpu"], help="gpu=B-lite张量beam")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--beam-width", type=int, default=128)
    ap.add_argument("--max-pool", type=int, default=128)
    ap.add_argument("--top-edits", type=int, default=96)
    ap.add_argument("--n-center", type=int, default=16)
    ap.add_argument("--top-pairs", type=int, default=120)
    ap.add_argument("--resume-cache", action="store_true", help="跳过缓存中已完成样本并按原子分片续算")
    a = ap.parse_args(argv)
    precompute(a.data, a.out, a.ckpt, a.split, a.limit_chains, a.workers,
               sample_chains=a.sample_chains, seed=a.seed, beam=a.beam, device=a.device,
               beam_width=a.beam_width, max_pool=a.max_pool, top_edits=a.top_edits,
               n_center=a.n_center, top_pairs=a.top_pairs, resume_cache=a.resume_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
