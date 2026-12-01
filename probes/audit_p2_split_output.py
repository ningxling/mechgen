# -*- coding: utf-8 -*-
"""阶段5切分输出的独立验收：防泄漏 + 指纹齐全 + 化学内容逐条不变。

流式有界内存：源只存 chain_id→化学哈希（~50MB），不载入图对象。
"""
from __future__ import annotations
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2.io import read_split, list_shards

SOURCE = ROOT / "data" / "flower"
OUT = ROOT / "data" / "flower_split_v1"
SPLITS = ("train", "val", "test")


def chem_hash(rec):
    g = json.dumps(rec.get("graph0"), sort_keys=True, separators=(",", ":"))
    d = json.dumps(rec.get("deltas"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((g + "\x00" + d).encode()).digest()


def main():
    # Pass 1：源 chain_id → 化学哈希（流式，不存图）
    src = {}
    src_n = 0
    for s in SPLITS:
        for rec in read_split(str(SOURCE), s):
            cid = rec["chain_id"]
            assert cid not in src, f"源重复 chain_id {cid}"
            src[cid] = chem_hash(rec)
            src_n += 1
    print(f"源记录 {src_n}")

    # Pass 2：输出逐条校验
    seen = set()
    fp_split = {}
    counts = Counter()
    leak = 0
    chem_mismatch = 0
    fp_missing = 0
    split_mismatch = 0
    no_graph = 0
    out_n = 0
    for s in SPLITS:
        if not list_shards(OUT, s):
            continue
        for rec in read_split(str(OUT), s):
            out_n += 1
            cid = rec["chain_id"]
            assert cid not in seen, f"输出重复 chain_id {cid}"
            seen.add(cid)
            counts[s] += 1
            meta = rec.get("meta") or {}
            if meta.get("split") != s:
                split_mismatch += 1
            # 化学内容必须与源完全一致
            if src.get(cid) != chem_hash(rec):
                chem_mismatch += 1
            if rec.get("graph0"):
                fp = meta.get("fingerprint")
                if not isinstance(fp, str) or len(fp) != 24:
                    fp_missing += 1
                else:
                    old = fp_split.setdefault(fp, s)
                    if old != s:
                        leak += 1
            else:
                no_graph += 1
                if meta.get("fingerprint_status") != "no_graph0":
                    fp_missing += 1

    manifest = json.loads((OUT / "split_manifest.json").read_text(encoding="utf-8"))
    checks = [
        ("输出记录数 == 源记录数", out_n == src_n, f"{out_n} vs {src_n}"),
        ("全局 chain_id 唯一", len(seen) == out_n, f"{len(seen)}"),
        ("meta.split 与所在 split 一致", split_mismatch == 0, split_mismatch),
        ("化学内容(graph0/deltas)逐条与源一致", chem_mismatch == 0, chem_mismatch),
        ("图链指纹齐全(24hex)", fp_missing == 0, fp_missing),
        ("同指纹跨 split 泄漏 == 0", leak == 0, leak),
        ("无图记录保留并标记", no_graph == manifest["no_graph0"], f"{no_graph} vs {manifest['no_graph0']}"),
        ("各 split 计数与 manifest 一致", all(counts[s] == manifest["counts"][s] for s in SPLITS), dict(counts)),
    ]
    print("\n" + "=" * 64)
    ok = True
    for name, passed, detail in checks:
        print(("PASS" if passed else "FAIL"), name, "|", detail)
        ok = ok and passed
    print("=" * 64)
    print("新切分:", dict(counts), "唯一指纹:", len(fp_split))
    print("全部通过" if ok else "存在失败")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
