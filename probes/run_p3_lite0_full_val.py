# -*- coding: utf-8 -*-
"""Lite-0全量val流式调度与内存保护。保留原始819步probe文件与模型逻辑。"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, types
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes import probe_p3_lite0_score_first as core_probe
from probes import lite0_stream_select as stream
from mechgen.p2.schema import dict_to_graph
from mechgen.p3 import batching as B


def _same(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-out", required=True)
    ap.add_argument("--selection-only", action="store_true")
    ap.add_argument("--equivalence-only", type=int, default=0, help="少量原selector与流式selector的输入等价性")
    args, forwarded = ap.parse_known_args(argv)
    t0 = time.perf_counter()
    profile = {"pid": os.getpid(), "args_forwarded": forwarded,
               "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "stream_selector_sha256": hashlib.sha256(Path(stream.__file__).read_bytes()).hexdigest(),
               "original_probe_sha256": hashlib.sha256(Path(core_probe.__file__).read_bytes()).hexdigest(),
               "selector": "bounded_stream_no_record_accumulation", "memory_limit_gb": 8.0,
               "selection_only": bool(args.selection_only),
               "memory_samples": []}
    profile["initial"] = stream.process_memory(8.0)
    print(json.dumps({"driver_start": profile["pid"], "profile": str(args.profile_out),
                      "memory_limit_gb": 8.0}), flush=True)

    def checked_select(cache, cache_size, limit, stride, start):
        # 返回惰性迭代器；不再建立selected records全集。
        return stream.select_records(cache, cache_size, limit, stride, start,
                                     limit_gb=8.0, audit_every=32,
                                     on_progress=profile["memory_samples"].append)

    cache = ROOT / "data/p3_cache_val_ep28_b128p128"
    if args.selection_only:
        profile["mode"] = "stream_full_selection_no_generation"
        iterator, metadata = checked_select(cache, 41745, 41745, 1, 0)
        seen = set()
        for cache_index, rec in iterator:
            assert cache_index not in seen
            seen.add(cache_index)
            # 只保留索引；不保留graph对象/输入。下一条到来时立即释放当前记录。
            del rec
            if len(seen) % 512 == 0:
                print(json.dumps({"streamed": len(seen), "memory": stream.process_memory(8.0)}), flush=True)
        assert len(seen) == 41745 and seen == set(range(41745))
    elif args.equivalence_only:
        n = min(args.equivalence_only, 256)
        profile["mode"] = "legacy_vs_stream_input_equivalence"
        # 仅少量对照才允许旧selector物化；禁止在这里调用全量旧selector。
        original = core_probe._select_records
        with torch.no_grad():
            old_items, old_meta = original(cache, 41745, n, 1, 0)
            iterator, new_meta = checked_select(cache, 41745, n, 1, 0)
            assert old_meta == new_meta
            n_inputs = n_graphs = 0
            for (index_a, old_rec), (index_b, new_rec) in zip(old_items, iterator):
                assert index_a == index_b
                sa = types.SimpleNamespace(inputs=old_rec["inputs"], kind=old_rec["kind"])
                sb = types.SimpleNamespace(inputs=new_rec["inputs"], kind=new_rec["kind"])
                ba, bb = B.collate([sa]), B.collate([sb])
                assert ba.keys() == bb.keys()
                for key in ba:
                    if torch.is_tensor(ba[key]):
                        assert torch.equal(ba[key], bb[key]), f"stream input不等价: {index_a}/{key}"
                    else:
                        assert _same(ba[key], bb[key])
                n_inputs += 1
                assert dict_to_graph(old_rec["g_t"]).signature() == dict_to_graph(new_rec["g_t"]).signature()
                assert old_rec["gold_next_sig"] == new_rec["gold_next_sig"]
                n_graphs += 1
            assert n_inputs == n_graphs == n
            profile["equivalence"] = {"n": n, "identical_encoder_inputs": n_inputs,
                                      "identical_graph_signatures": n_graphs,
                                      "identical_grid_metadata": True}
    else:
        profile["mode"] = "stream_real_generation"
        original = core_probe._select_records
        core_probe._select_records = checked_select
        try:
            core_probe.main(forwarded)
        finally:
            core_probe._select_records = original
    profile["final"] = stream.process_memory(8.0)
    profile["seconds"] = round(time.perf_counter() - t0, 3)
    profile["success"] = True
    out = Path(args.profile_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"profile_out": str(out), "mode": profile["mode"],
                      "seconds": profile["seconds"], "memory": profile["final"],
                      "success": True}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
