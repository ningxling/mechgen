# -*- coding: utf-8 -*-
"""按 reaction_fingerprint 的 assignment 写出新的链级 split。

不改 Graph/Delta；meta.fingerprint 与 meta.split 更新，provenance 保留原 split。
无 graph0 的特殊/失败记录没有指纹，保留原 split 并标 no_graph0。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict

import mechgen.p2.reaction_fingerprint as F
from mechgen.p2 import training_view as TV
from mechgen.p2.io import ChainWriter, list_shards, read_shard, read_split


def load_assignments(data_dir: Path, assign_dir: Path) -> Dict[str, Dict[str, Any]]:
    data_dir, assign_dir = Path(data_dir), Path(assign_dir)
    m = json.loads((assign_dir / "manifest.json").read_text(encoding="utf-8"))
    if m.get("partial"):
        raise ValueError("不能使用 limit 产生的部分 assignment 做正式切分")
    if m.get("fingerprint_version") != F.FINGERPRINT_VERSION:
        raise ValueError("指纹算法版本不匹配")
    if m.get("split_version") != F.SPLIT_VERSION:
        raise ValueError("切分算法版本不匹配")
    if m.get("data_fingerprint") != TV.data_fingerprint(data_dir):
        raise ValueError("assignment 与源数据内容 hash 不匹配")
    out = {}
    for rec in read_shard(assign_dir / "assignments.jsonl.zst", strict=True):
        cid = rec.get("chain_id")
        if cid in out:
            raise ValueError(f"assignment 重复 chain_id: {cid}")
        fp = rec.get("fingerprint")
        if not isinstance(fp, str) or len(fp) != 24:
            raise ValueError(f"非法指纹: {fp!r}")
        new = rec.get("new_split")
        if new != F.assign_split(fp):
            raise ValueError(f"assignment 的 split 与指纹重算不符: {cid}")
        out[cid] = rec
    if len(out) != m.get("chains"):
        raise ValueError("assignment 记录数与 manifest 不符")
    return out


def apply_split(data_dir: Path, assign_dir: Path, out_dir: Path) -> Dict[str, Any]:
    data_dir, assign_dir, out_dir = Path(data_dir), Path(assign_dir), Path(out_dir)
    assignments = load_assignments(data_dir, assign_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen_chain = set()
    fp_new_split = {}
    used_assignments = set()

    # 每个目标 split 的 writer 必须只创建一次；不能逐记录开关文件。
    with ExitStack() as stack:
        writers = {s: stack.enter_context(ChainWriter(out_dir, s))
                   for s in ("train", "val", "test")}
        for split in ("train", "val", "test"):
            if not list_shards(data_dir, split):
                continue
            for rec in read_split(str(data_dir), split):
                cid = rec["chain_id"]
                if cid in seen_chain:
                    raise ValueError(f"源数据重复 chain_id: {cid}")
                seen_chain.add(cid)
                rec = dict(rec)
                rec["meta"] = dict(rec.get("meta") or {})
                rec["provenance"] = dict(rec.get("provenance") or {})
                rec["provenance"]["source_split"] = split
                rec["provenance"]["fingerprint_version"] = F.FINGERPRINT_VERSION
                rec["provenance"]["split_version"] = F.SPLIT_VERSION
                if rec.get("graph0"):
                    a = assignments.get(cid)
                    if a is None:
                        raise ValueError(f"含图链缺 assignment: {cid}")
                    new = a["new_split"]
                    used_assignments.add(cid)
                    rec["meta"]["fingerprint"] = a["fingerprint"]
                    rec["provenance"]["reaction_sha256"] = a["reaction_sha256"]
                else:
                    # 无图特殊/失败记录不构成机理训练数据，保留原 split。
                    new = split
                    rec["meta"]["fingerprint"] = ""
                    rec["meta"]["fingerprint_status"] = "no_graph0"
                    stats["no_graph0"] += 1
                rec["meta"]["split"] = new
                if rec["meta"]["fingerprint"]:
                    fp = rec["meta"]["fingerprint"]
                    old = fp_new_split.setdefault(fp, new)
                    if old != new:
                        raise ValueError(f"同一指纹跨新 split: {fp}: {old}/{new}")
                stats[new] += 1
                stats[f"{split}->{new}"] += 1
                writers[new].write(rec)

    if used_assignments != set(assignments):
        raise ValueError("存在未使用 assignment，源链覆盖不完整")
    # 二次独立读取，检查索引、链唯一和跨 split 泄漏。
    counts = {}
    seen_read = set()
    for new in ("train", "val", "test"):
        n = 0
        if stats[new] == 0:
            # 小子集可能某个 split 恰好为空，这不是错误，也不能伪称有分片。
            counts[new] = 0
            continue
        for rec in read_split(str(out_dir), new):
            n += 1
            cid = rec["chain_id"]
            if cid in seen_read:
                raise ValueError(f"输出重复 chain_id: {cid}")
            seen_read.add(cid)
            if rec.get("graph0") and not rec["meta"].get("fingerprint"):
                raise ValueError(f"含图链缺指纹: {cid}")
        counts[new] = n
        if n != stats[new]:
            raise ValueError(f"输出记录数与索引/统计不一致: {new}")
    report = {
        "source_data_fingerprint": TV.data_fingerprint(data_dir),
        "fingerprint_version": F.FINGERPRINT_VERSION,
        "split_version": F.SPLIT_VERSION,
        "source_assignments": str(assign_dir),
        "counts": counts,
        "matrix": {k: v for k, v in stats.items() if "->" in k},
        "no_graph0": stats["no_graph0"],
        "unique_chains": len(seen_read),
        "used_fingerprint_assignments": len(used_assignments),
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="应用反应指纹哈希切分")
    ap.add_argument("--data", default=str(root / "data" / "flower"))
    ap.add_argument("--assign", default=str(root / "data" / "fingerprint_split_v1"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = apply_split(Path(a.data), Path(a.assign), Path(a.out))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
