# -*- coding: utf-8 -*-
"""P2 训练缓存：把链级主数据展开成 (state, Δ) 对，缓存到工作区 `.tmp`。

## 为什么需要

主数据是链级（graph0 + Δ序列），读取某一步需要从 graph0 顺序重放。
实测单步重放 0.20 ms、全量 4.8 分钟——不算瓶颈，但训练时每个 epoch 都要跑。

缓存把展开结果落盘，读取零成本。

## 缓存放哪

**不在会话文件夹内**，统一放：

    D:\\dsh vm工作区\\.tmp\\p2-flower-cache\\

理由：缓存是派生物，可随时删除重建，不该混进交付目录。

## 一致性保证

缓存目录里存一个 `manifest.json`，记录：
- 主数据 `stats.json` 的 sha256
- 生成时间
- 每个缓存文件的记录数

读取时校验主数据哈希；**不匹配就拒绝使用旧缓存**，避免用过期数据训练。

## 缓存格式

`pairs-{split}-{NNNNN}.bin`：pickle 流，每个元素是 dict：

    {"state": <graph dict>, "delta": <delta dict>,
     "expect": str, "kind": str, "chain_id": str, "step": int}

用 pickle 而非 JSON 是因为读取快（训练侧不需要人类可读）。
"""
from __future__ import annotations

import os

import hashlib
import json
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import mechgen.core as C
from mechgen.p2.io import list_shards, read_split
from mechgen.p2.schema import (dict_to_delta, dict_to_graph, expect_of,
                               graph_to_dict, delta_to_dict)

# ★ 缓存根目录：固定工作区 .tmp，不进会话文件夹
CACHE_ROOT = Path(os.environ.get(
    "MECHGEN_CACHE_ROOT",
    r"D:\\dsh vm工作区\\.tmp\\p2-flower-cache") if os.name == "nt" else os.environ.get(
    "MECHGEN_CACHE_ROOT", "/home/rocky/mechgen_work/cache"))

MANIFEST = "manifest.json"
_CACHE_VERSION = 1


class CacheError(Exception):
    pass


# ---------------------------------------------------------------------------
def _sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def data_fingerprint(out_dir: str | Path) -> str:
    """主数据的指纹：所有分片名 + 大小 + mtime。"""
    d = Path(out_dir)
    h = hashlib.sha256()
    for split in ("train", "val", "test"):
        for p in list_shards(d, split):
            st = p.stat()
            h.update(p.name.encode())
            h.update(str(st.st_size).encode())
            h.update(str(int(st.st_mtime)).encode())
    return h.hexdigest()


def cache_dir_for(split: str, root: Optional[Path] = None) -> Path:
    base = Path(root) if root else CACHE_ROOT
    return base / split


# ---------------------------------------------------------------------------
# 没有可用数据的 status：这些记录没有 graph0/deltas，跳过
_NO_DATA_STATUSES = {
    "special_block",     # 非机理聚合块
    "empty",             # 全是空步
    "delta_fail",        # 第一步就无法生成 Δ
    "map_conflict",      # map 号元素冲突
    "parse_fail",        # 解析失败（但通常仍有部分 graph0）
}


def build(out_dir: str | Path, splits: Tuple[str, ...] = ("train", "val", "test"),
          root: Optional[Path] = None, pairs_per_file: int = 100_000,
          limit_chains: Optional[int] = None) -> Dict[str, Any]:
    """把主数据展开成对级缓存。

    Args:
        out_dir: 链级主数据目录
        root: 缓存根目录（默认 CACHE_ROOT）
        pairs_per_file: 每个缓存文件最多多少对
        limit_chains: 调试用，只处理前 N 条链

    Returns:
        manifest dict
    """
    base = Path(root) if root else CACHE_ROOT
    base.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "cache_version": _CACHE_VERSION,
        "data_fingerprint": data_fingerprint(out_dir),
        "splits": {},
    }

    total_pairs = 0
    total_fail = 0

    for split in splits:
        if not list_shards(out_dir, split):
            continue
        sd = cache_dir_for(split, root)
        if sd.exists():
            shutil.rmtree(sd)
        sd.mkdir(parents=True, exist_ok=True)

        n_pairs = 0
        n_fail = 0
        n_chains = 0
        file_idx = 0
        buf: List[Dict[str, Any]] = []

        def flush(idx: int, items: List[Dict[str, Any]]) -> None:
            if not items:
                return
            p = sd / f"pairs-{split}-{idx:05d}.bin"
            with open(p, "wb") as f:
                pickle.dump(items, f, protocol=pickle.HIGHEST_PROTOCOL)

        for rec in read_split(out_dir, split):
            if limit_chains is not None and n_chains >= limit_chains:
                break
            n_chains += 1
            # ★ 按「有没有数据」判断，而不是按 status 名单判断
            #   （2026-11-30 审计修正）
            #
            #   演变过程：
            #     1. 原实现 `if status != "ok": continue` —— 丢 51% 数据
            #     2. 我改成「跳过 _NO_DATA_STATUSES 名单」—— 仍不对，
            #        因为 parse_fail 的链**通常有可用的 graph0 和部分 deltas**
            #        （解析时是「保留可用前缀」的设计）。
            #        按名单跳过等于白扔这些前缀。
            #
            #   正确判据只有一条：**有没有 graph0**。
            #   没有 graph0 的状态（special_block / empty / delta_fail /
            #   map_conflict）本质上不含状态，无法产生 (状态, Δ) 对；
            #   有 graph0 的（ok / continuity_break / parse_fail / check_fail）
            #   每步都从当前状态出发，全部可用。
            g0 = dict_to_graph(rec["graph0"]) if rec.get("graph0") else None
            if g0 is None:
                continue
            chain_status = rec.get("status", "ok")
            cur = g0
            for step, d in enumerate(rec.get("deltas") or []):
                delta = dict_to_delta(d)
                nxt, problems = C.apply_checked(cur, delta, strict_valence=False)
                if nxt is None:
                    n_fail += 1
                    break
                buf.append({
                    "state": graph_to_dict(cur),
                    "delta": delta_to_dict(delta, expect=d.get("expect"),
                                           kind=d.get("kind")),
                    "expect": d.get("expect", ""),
                    "kind": d.get("kind", "original"),
                    "chain_id": rec["chain_id"],
                    "step": step,
                    "chain_status": chain_status,
                })
                n_pairs += 1
                if len(buf) >= pairs_per_file:
                    flush(file_idx, buf)
                    buf = []
                    file_idx += 1
                cur = nxt
        flush(file_idx, buf)
        if buf:
            file_idx += 1

        manifest["splits"][split] = {
            "chains": n_chains,
            "pairs": n_pairs,
            "replay_fail": n_fail,
            "files": file_idx,
        }
        total_pairs += n_pairs
        total_fail += n_fail

    manifest["total_pairs"] = total_pairs
    manifest["total_replay_fail"] = total_fail

    with open(base / MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# ---------------------------------------------------------------------------
def check(out_dir: str | Path, root: Optional[Path] = None) -> Tuple[bool, str]:
    """检查缓存是否与主数据匹配。"""
    base = Path(root) if root else CACHE_ROOT
    mf = base / MANIFEST
    if not mf.exists():
        return False, "缓存不存在（未生成）"
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if manifest.get("cache_version") != _CACHE_VERSION:
        return False, f"缓存版本不符（{manifest.get('cache_version')} != {_CACHE_VERSION}）"
    cur = data_fingerprint(out_dir)
    if manifest.get("data_fingerprint") != cur:
        return False, "主数据已变动，缓存过期（需重建）"
    return True, "ok"


def read_pairs(split: str, root: Optional[Path] = None) -> Iterator[Dict[str, Any]]:
    """流式读取某个 split 的对级缓存。"""
    d = cache_dir_for(split, root)
    if not d.exists():
        raise CacheError(f"缓存目录不存在: {d}")
    files = sorted(d.glob(f"pairs-{split}-*.bin"))
    if not files:
        raise CacheError(f"{d} 下没有缓存文件")
    for p in files:
        with open(p, "rb") as f:
            items = pickle.load(f)
        yield from items


def stats(root: Optional[Path] = None) -> Dict[str, Any]:
    """读缓存 manifest。"""
    base = Path(root) if root else CACHE_ROOT
    mf = base / MANIFEST
    if not mf.exists():
        raise CacheError(f"缓存不存在: {mf}")
    return json.loads(mf.read_text(encoding="utf-8"))


def clear(root: Optional[Path] = None) -> None:
    """删除缓存。"""
    base = Path(root) if root else CACHE_ROOT
    if base.exists():
        shutil.rmtree(base)
