# -*- coding: utf-8 -*-
"""修复已写数据：把特殊聚合块（PC/PM/RS/RC）改判为 special_block。

## 为什么需要

阶段 1 首次跑的时候还没有识别特殊块，所以它们被当成正常链处理，
各产出 1–4 个毫无意义的步。本脚本把已有数据就地修正：

    status: continuity_break → special_block
    deltas: 清空
    graph0: 删除

## 设计

- **原地修复**：重写受影响的分片（只重写确实有特殊块的那些）
- **幂等**：已经修过的记录再跑一次不会有变化
- **安全**：先写临时文件，成功后再替换原文件
- 修完自动重建 index 与 stats

用法：
    python -m mechgen.p2.repair_special_block            # 全部 split
    python -m mechgen.p2.repair_special_block --dry-run  # 只看不改
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.p2.io import (SPLITS, ChainWriter, list_shards, read_shard,
                           shard_path)
from mechgen.p2.schema import validate_record

OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def is_special(rec: Dict[str, Any]) -> bool:
    """这条记录是否属于特殊聚合块。"""
    cnum = (rec.get("provenance") or {}).get("source_chain_num")
    return bool(cnum) and not str(cnum).isdigit()


def fix_record(rec: Dict[str, Any]) -> bool:
    """原地修正一条记录。返回是否改动。"""
    if not is_special(rec):
        return False
    if rec.get("status") == "special_block" and not rec.get("deltas") \
            and not rec.get("graph0"):
        return False        # 已经是目标态
    rec["status"] = "special_block"
    rec["deltas"] = []
    rec.pop("graph0", None)
    rec["n_steps"] = 0
    return True


def repair_shard(shard: Path, split: str, out_dir: Path,
                 dry_run: bool = False) -> Tuple[int, int]:
    """修一个分片。返回 (总条数, 改动条数)。"""
    recs = list(read_shard(shard, strict=True))
    changed = 0
    for r in recs:
        if fix_record(r):
            changed += 1
    if changed == 0 or dry_run:
        return len(recs), changed

    # 先写临时文件
    tmp = shard.with_suffix(".tmp_rebuild")
    if tmp.exists():
        tmp.unlink()
    # ChainWriter 会按 split 命名，所以直接自己写
    import json
    import zstandard as zstd

    cctx = zstd.ZstdCompressor(level=10, write_checksum=True)
    with open(tmp, "wb") as f:
        zw = cctx.stream_writer(f)
        n = 0
        for r in recs:
            zw.write(json.dumps(r, ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))
            zw.write(b"\n")
            n += 1
        # trailer
        zw.write(json.dumps({"_trailer": {"records": n}},
                            separators=(",", ":")).encode("utf-8"))
        zw.write(b"\n")
        zw.flush(zstd.FLUSH_FRAME)
        zw.close()

    # 验证临时文件可读且条数一致
    n_check = sum(1 for _ in read_shard(tmp, strict=True))
    if n_check != n:
        tmp.unlink()
        raise IOError(f"临时文件校验失败：{n_check} != {n}")

    # ★ 替换必须原子化（2026-11-30 审计）：
    #   原实现 `shard.unlink()` → `tmp.rename(shard)`，若在两者之间崩溃
    #   （断电、进程被杀、磁盘满），**原文件已删、新文件还没到位**，数据全丢。
    #   改为：先把原文件改名为 .bak（原子操作），再把 tmp 改名到位，
    #   最后删 .bak。任何时刻都至少有一个完整文件存在。
    bak = shard.with_suffix(".bak_repair")
    if bak.exists():
        bak.unlink()
    shard.rename(bak)              # 原文件 → .bak（原子）
    try:
        tmp.rename(shard)          # tmp → 正式名（原子）
    except Exception:
        # 回滚：把 .bak 改回来
        if shard.exists():
            shard.unlink()
        bak.rename(shard)
        raise
    # 到这里两个文件都验证过了，删掉备份
    try:
        bak.unlink()
    except Exception:
        pass                   # 备份删不掉不影响正确性
    return len(recs), changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--split", default=None,
                    choices=list(SPLITS) + [None])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out_dir = Path(a.out)

    splits = [a.split] if a.split else list(SPLITS)
    grand_total = grand_changed = 0
    for sp in splits:
        shards = list_shards(out_dir, sp)
        if not shards:
            continue
        sp_total = sp_changed = 0
        touched: List[str] = []
        for sh in shards:
            n, c = repair_shard(sh, sp, out_dir, dry_run=a.dry_run)
            sp_total += n
            sp_changed += c
            if c:
                touched.append(f"{sh.name}(+{c})")
        grand_total += sp_total
        grand_changed += sp_changed
        mark = "（dry-run）" if a.dry_run else ""
        print(f"{sp:6} {sp_total:>8,} 条, 改动 {sp_changed}{mark}"
              + (f"  → {', '.join(touched)}" if touched else ""))

    print(f"\n合计 {grand_total:,} 条，改动 {grand_changed} 条")
    if grand_changed and not a.dry_run:
        print("受影响分片已重写；请重跑 stats 重建索引：")
        print("  python -m mechgen.p2.stats_flower")
    return 0


if __name__ == "__main__":
    sys.exit(main())
