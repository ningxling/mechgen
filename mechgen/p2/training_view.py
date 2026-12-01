# -*- coding: utf-8 -*-
"""P2 阶段 4：链级上下文 + 逐步训练对（版本 2）。

与旧 cache v1 的区别：
  - 初始图和最终目标图**按链存一次**，每步只引用 chain_id；
  - 显式记录条件可用性、target_scope、provenance 和 kind；
  - 用文件内容 hash（不是 mtime）绑定源数据；
  - JSONL+zstd、逐文件 trailer、`.partial` 完成后才改名；
  - 构建与独立验证都逐步 apply_checked + expect，不静默跳步。

pickle 不使用，缓存既可审计也能跨语言读取。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import zstandard as zstd

import mechgen.core as C
from mechgen.p2.io import DEFAULT_LEVEL, list_shards, read_shard, read_split
from mechgen.p2.schema import (delta_to_dict, dict_to_delta, dict_to_graph,
                               expect_of, graph_to_dict)

VIEW_VERSION = 2
DEFAULT_ROOT = Path(os.environ.get(
    "MECHGEN_TRAINING_VIEW_ROOT",
    r"D:\dsh vm工作区\.tmp\mechgen-training-view-v2"))


class ViewError(Exception):
    pass


def data_fingerprint(data_dir: Path) -> str:
    """只对源数据内容负责：文件名 + 文件内容，不含 mtime。"""
    h = hashlib.sha256()
    data_dir = Path(data_dir)
    for split in ("train", "val", "test"):
        for p in list_shards(data_dir, split):
            h.update(split.encode())
            h.update(p.name.encode())
            with open(p, "rb") as f:
                while True:
                    b = f.read(4 * 1024 * 1024)
                    if not b:
                        break
                    h.update(b)
    return h.hexdigest()


def _manifest_path(root: Path) -> Path:
    return root / "manifest.json"


def _read_manifest(root: Path, required: bool = True) -> Dict[str, Any]:
    p = _manifest_path(root)
    if not p.exists():
        if required:
            raise ViewError(f"训练视图 manifest 不存在: {p}")
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ViewError(f"训练视图 manifest 不可读: {e}") from e


def _validate_manifest(root: Path, data_dir: Path, split: str,
                       allow_partial: bool = False) -> Dict[str, Any]:
    m = _read_manifest(root)
    if m.get("view_version") != VIEW_VERSION:
        raise ViewError(f"训练视图版本不兼容: {m.get('view_version')}")
    expected = data_fingerprint(data_dir)
    if m.get("data_fingerprint") != expected:
        raise ViewError("训练视图与源数据 hash 不匹配，拒绝使用旧缓存")
    info = (m.get("splits") or {}).get(split)
    if not info:
        raise ViewError(f"训练视图没有 split={split}")
    if info.get("partial") and not allow_partial:
        raise ViewError(f"split={split} 是 limit_chains 产生的部分缓存，不得用于正式训练")
    return m


@contextmanager
def _writer(path: Path):
    """原子 JSONL+zstd writer；trailer 记录数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".partial")
    count = 0
    with open(part, "wb") as raw:
        cctx = zstd.ZstdCompressor(level=DEFAULT_LEVEL, write_checksum=True)
        zw = cctx.stream_writer(raw)
        try:
            def write(rec: Dict[str, Any]) -> None:
                nonlocal count
                zw.write(json.dumps(rec, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8"))
                zw.write(b"\n")
                count += 1
                if count % 1000 == 0:
                    zw.flush(zstd.FLUSH_FRAME)
                    raw.flush()
            yield write
            zw.write(json.dumps({"_trailer": {"records": count}},
                                separators=(",", ":")).encode("utf-8"))
            zw.write(b"\n")
            zw.flush(zstd.FLUSH_FRAME)
            raw.flush()
            zw.close()
            raw.close()          # Windows：先关闭句柄，才允许 rename/replace
            os.replace(part, path)
        finally:
            try:
                zw.close()
            except Exception:
                pass
            try:
                raw.close()
            except Exception:
                pass


def _context(rec: Dict[str, Any], initial: C.Graph, target: C.Graph,
             terminal: bool) -> Dict[str, Any]:
    provenance = dict(rec.get("provenance") or {})
    conditions = (rec.get("meta") or {}).get("conditions")
    if conditions is None:
        conditions = {
            "availability": "unknown",
            "source": "flower_new_dataset",
            "fields": {},
            "note": "FlowER 没有独立条件元数据；unknown 不代表无条件或零值",
        }
    return {
        "_type": "chain_context_v2",
        "chain_id": rec["chain_id"],
        "initial_graph": graph_to_dict(initial),
        "target_graph": graph_to_dict(target),
        "target_scope": "full_state",
        "conditions": conditions,
        "status": rec.get("status"),
        "terminal_step_exists": terminal,
        "provenance": provenance,
        "source_meta": rec.get("meta") or {},
    }


def build_view(data_dir: Path, root: Path, split: str,
               limit_chains: Optional[int] = None) -> Dict[str, Any]:
    """构建一个 split。任何重放/expect 失败都中止并报告，不静默丢链。"""
    data_dir, root = Path(data_dir), Path(root)
    sd = root / split
    sd.mkdir(parents=True, exist_ok=True)
    stat = {
        "chains": 0, "steps": 0, "original": 0, "bridge": 0,
        "skipped_no_graph": 0, "skipped_chain_ids": [],
        "partial": limit_chains is not None,
    }
    n_seen = 0
    with _writer(sd / f"contexts-{split}.jsonl.zst") as wc, \
            _writer(sd / f"pairs-{split}-00000.jsonl.zst") as wp:
        for rec in read_split(str(data_dir), split):
            if limit_chains is not None and n_seen >= limit_chains:
                break
            n_seen += 1
            if not rec.get("graph0"):
                stat["skipped_no_graph"] += 1
                stat["skipped_chain_ids"].append(rec.get("chain_id"))
                continue
            cur = dict_to_graph(rec["graph0"])
            initial = cur
            deltas = rec.get("deltas") or []
            for i, d_dict in enumerate(deltas):
                dd = dict_to_delta(d_dict)
                nxt, why = C.apply_checked(cur, dd, strict_valence=False)
                if nxt is None:
                    raise ViewError(f"{rec['chain_id']} 第{i}步 apply 失败: {why}")
                expect = d_dict.get("expect")
                if expect and expect_of(nxt) != expect:
                    raise ViewError(f"{rec['chain_id']} 第{i}步 expect 不匹配")
                kind = d_dict.get("kind")
                wp({
                    "_type": "training_pair_v2",
                    "chain_id": rec["chain_id"], "step": i,
                    "state": graph_to_dict(cur), "delta": d_dict,
                    "expect": expect, "kind": kind,
                    "is_terminal": i == len(deltas) - 1,
                })
                stat["steps"] += 1
                stat[kind] = stat.get(kind, 0) + 1
                cur = nxt
            wc(_context(rec, initial, cur, bool(deltas)))
            stat["chains"] += 1
    stat["split"] = split
    stat["context_records"] = stat["chains"]
    stat["pair_records"] = stat["steps"]
    stat["context_file"] = f"contexts-{split}.jsonl.zst"
    stat["pair_files"] = [f"pairs-{split}-00000.jsonl.zst"]
    return stat


def _verify_counts(root: Path, info: Dict[str, Any]) -> None:
    split = info["split"]
    n_context = sum(1 for _ in read_shard(root / split / info["context_file"], strict=True))
    if n_context != info["context_records"]:
        raise ViewError(f"{split} 上下文 trailer/记录数不符: {n_context} != {info['context_records']}")
    n_pairs = 0
    for name in info["pair_files"]:
        n_pairs += sum(1 for _ in read_shard(root / split / name, strict=True))
    if n_pairs != info["pair_records"]:
        raise ViewError(f"{split} 训练对 trailer/记录数不符: {n_pairs} != {info['pair_records']}")


def build(data_dir: Path, root: Path = DEFAULT_ROOT,
          splits: Tuple[str, ...] = ("train", "val", "test"),
          limit_chains: Optional[int] = None) -> Dict[str, Any]:
    data_dir, root = Path(data_dir), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = data_fingerprint(data_dir)
    manifest = {
        "view_version": VIEW_VERSION,
        "data_fingerprint": fingerprint,
        "source_data_dir": str(data_dir),
        "created_unix": time.time(),
        "splits": {},
    }
    old = _read_manifest(root, required=False)
    if (old.get("view_version") == VIEW_VERSION
            and old.get("data_fingerprint") == fingerprint):
        manifest["splits"] = dict(old.get("splits") or {})
    for split in splits:
        if not list_shards(data_dir, split):
            raise ViewError(f"源数据缺 split={split}")
        info = build_view(data_dir, root, split, limit_chains)
        _verify_counts(root, info)
        manifest["splits"][split] = info
        print(f"  {split}: {info['chains']:,} 链 / {info['steps']:,} 步", flush=True)
    tmp = _manifest_path(root).with_suffix(".partial")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, _manifest_path(root))
    return manifest


def read_contexts(root: Path, data_dir: Path, split: str,
                  allow_partial: bool = False) -> Dict[str, Dict[str, Any]]:
    info = _validate_manifest(root, data_dir, split, allow_partial)["splits"][split]
    out = {}
    for rec in read_shard(root / split / info["context_file"], strict=True):
        if rec.get("_type") != "chain_context_v2":
            raise ViewError("上下文类型错误")
        cid = rec.get("chain_id")
        if cid in out:
            raise ViewError(f"重复 chain_id 上下文: {cid}")
        out[cid] = rec
    return out


def iter_pairs(root: Path, data_dir: Path, split: str,
               allow_partial: bool = False,
               attach_context: bool = True) -> Iterator[Dict[str, Any]]:
    info = _validate_manifest(root, data_dir, split, allow_partial)["splits"][split]
    contexts = read_contexts(root, data_dir, split, allow_partial) if attach_context else None
    for name in info["pair_files"]:
        for pair in read_shard(root / split / name, strict=True):
            if pair.get("_type") != "training_pair_v2":
                raise ViewError("训练对类型错误")
            if attach_context:
                cid = pair.get("chain_id")
                if cid not in contexts:
                    raise ViewError(f"训练对缺少上下文: {cid}")
                pair = dict(pair)
                pair["context"] = contexts[cid]
            yield pair


def verify_view(data_dir: Path, root: Path, split: str,
                allow_partial: bool = False, max_pairs: Optional[int] = None,
                progress_every: int = 25000) -> Dict[str, int]:
    """独立读取序列化缓存，逐步重放并验证最终目标与链终止。

    contexts 与 pairs 按相同的链顺序写入，所以只需让两个迭代器同步前进；
    图上下文仅当前链驻留。chain_id 集合只用于保留重复上下文和链重访检查。
    """
    info = _validate_manifest(root, data_dir, split, allow_partial)["splits"][split]
    stat = {"pairs": 0, "contexts": 0, "expect_ok": 0,
            "terminal_ok": 0, "bad": 0}
    seen_contexts = set()

    def accept_context(rec: Dict[str, Any]) -> Dict[str, Any]:
        if rec.get("_type") != "chain_context_v2":
            raise ViewError("上下文类型错误")
        cid = rec.get("chain_id")
        if cid in seen_contexts:
            raise ViewError(f"重复 chain_id 上下文: {cid}")
        seen_contexts.add(cid)
        stat["contexts"] += 1
        return rec

    context_iter = iter(read_shard(root / split / info["context_file"], strict=True))
    pair_iter = iter(iter_pairs(root, data_dir, split, allow_partial,
                                attach_context=False))
    # 一个 pending pair 提供跨链 lookahead，不需要预读当前链之外的训练对。
    pending_pair = next(pair_iter, None)
    pair_chains = 0

    def finish_limited() -> Dict[str, int]:
        # read_contexts 过去即使用了 max_pairs 也会验证并计数全部上下文；
        # 这里流式 drain，保持返回语义而不保留任何图上下文。
        for rec in context_iter:
            accept_context(rec)
        return stat

    for context in context_iter:
        context = accept_context(context)
        cid = context["chain_id"]
        next_step = 0
        chain_pairs = 0
        chain_terminals = 0
        last_is_terminal = False

        while pending_pair is not None and pending_pair.get("chain_id") == cid:
            if max_pairs is not None and stat["pairs"] >= max_pairs:
                return finish_limited()
            pair = pending_pair
            stat["pairs"] += 1
            step = pair["step"]
            if step != next_step:
                raise ViewError(
                    f"训练步重复、乱序或跳步: {cid} 期望第{next_step}步，实际{step}")
            next_step += 1
            chain_pairs += 1
            try:
                state = dict_to_graph(pair["state"])
                dd = dict_to_delta(pair["delta"])
                nxt, why = C.apply_checked(state, dd, strict_valence=False)
                if nxt is None:
                    raise ViewError(f"apply 失败 {cid} 第{step}步: {why}")
                if expect_of(nxt) != pair["expect"]:
                    raise ViewError(f"expect 不匹配 {cid} 第{step}步")
                stat["expect_ok"] += 1
                last_is_terminal = bool(pair.get("is_terminal"))
                if last_is_terminal:
                    target = dict_to_graph(context["target_graph"])
                    if nxt.signature() != target.signature():
                        raise ViewError(f"终点图不匹配: {cid}")
                    stat["terminal_ok"] += 1
                    chain_terminals += 1
            except Exception:
                stat["bad"] += 1
                raise
            if progress_every and stat["pairs"] % progress_every == 0:
                print(f"  验证 {split}: {stat['pairs']:,} 步", flush=True)
            if max_pairs is not None and stat["pairs"] >= max_pairs:
                return finish_limited()
            pending_pair = next(pair_iter, None)

        if max_pairs is None:
            if not chain_pairs:
                # 空链合法；声明存在终步的链则不能静默丢掉全部训练对。
                if context.get("terminal_step_exists"):
                    raise ViewError(f"训练链缺少训练对: {cid}")
            else:
                pair_chains += 1
                if chain_terminals != 1 or not last_is_terminal:
                    raise ViewError(f"终止训练对数量或位置不符: {cid}")
            # 非空链处理完后，pending pair 必须属于后续尚未见到的上下文。
            if (pending_pair is not None
                    and pending_pair.get("chain_id") in seen_contexts):
                raise ViewError(f"训练链重访或乱序: {pending_pair.get('chain_id')}")

    if max_pairs is None:
        if pending_pair is not None:
            orphan_cid = pending_pair.get("chain_id")
            if orphan_cid in seen_contexts:
                raise ViewError(f"训练链重访或乱序: {orphan_cid}")
            raise ViewError(f"训练对缺少上下文: {orphan_cid}")
        if stat["pairs"] != info["pair_records"]:
            raise ViewError(f"验证步数不足: {stat['pairs']} != {info['pair_records']}")
        stat["terminal_ok_expected"] = pair_chains
        if stat["terminal_ok"] != stat["terminal_ok_expected"]:
            raise ViewError("终止训练对数量不符")
    return stat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P2 阶段4：链上下文+逐步训练对")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "data" / "flower"))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit-chains", type=int, default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    data_dir, root = Path(a.data), Path(a.root)
    if a.verify:
        for split in a.splits:
            print(verify_view(data_dir, root, split,
                              allow_partial=a.allow_partial))
    else:
        m = build(data_dir, root, tuple(a.splits), a.limit_chains)
        print(f"已生成 {len(m['splits'])} 个 split；manifest: {_manifest_path(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
