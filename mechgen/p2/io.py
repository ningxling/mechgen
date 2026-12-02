# -*- coding: utf-8 -*-
"""P2 数据格式：流式读写 + 分片。

## 为什么要流式

全量约 196 万步 / 25 万链。若一次性载入内存，按每条链 3 KB 估算要 750 MB，
再加上解析后的 Graph 对象（每个原子是一个 dataclass），实际会到数 GB。
VM 只有 3 GB 内存，本地也不该浪费。

所以：**写入累积到分片上限就落盘；读取逐行 yield**。

## 分片规则

每个 (split, 分片号) 一个文件：`{split}-{5位序号}.jsonl.zst`

分片上限默认 5 万条链。分片号从 0 递增。

## 压缩

用 zstd（环境已有 zstandard 0.25）。默认压缩级别 10。
"""
from __future__ import annotations

import io
import json
import warnings
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

class _LazyZstd:
    """zstandard 懒代理：训练只用 schema（纯 Python），不触发；读写 zst 时才导入。"""
    def __getattr__(self, name):
        import zstandard as _z
        globals()["zstd"] = _z
        return getattr(_z, name)
zstd = _LazyZstd()

from mechgen.p2.schema import FORMAT_VERSION, validate_record

DEFAULT_SHARD_SIZE = 50_000
DEFAULT_LEVEL = 10
# 每多少条强制落盘一次。太小会碎片化，太大会丢进度。
# 2000 条约 6 MB 原始数据，崩溃最多丢这些。
DEFAULT_FLUSH_EVERY = 2_000

SPLITS = ("train", "val", "test")


class IOError_(Exception):
    """读写错误。"""


def shard_name(split: str, idx: int) -> str:
    return f"{split}-{idx:05d}.jsonl.zst"


def shard_path(out_dir: str | Path, split: str, idx: int) -> Path:
    return Path(out_dir) / shard_name(split, idx)


def list_shards(out_dir: str | Path, split: str) -> List[Path]:
    """列出某个 split 的所有分片，按序号排序。"""
    d = Path(out_dir)
    if not d.exists():
        return []
    out = []
    for p in d.glob(f"{split}-*.jsonl.zst"):
        out.append(p)
    return sorted(out)


# ---------------------------------------------------------------------------
# 写
# ---------------------------------------------------------------------------
class ChainWriter:
    """按分片流式写链记录。

    >>> w = ChainWriter("data/flower", "train", shard_size=50000)
    >>> for rec in chains:
    ...     w.write(rec)
    >>> w.close()

    也支持 with 语法。

    ## ★ 定期落盘（2026-11-30 审计发现的严重隐患）

    实测 zstandard 的 `stream_writer` 在 `close()` 之前**几乎不写盘**：
    写 5 万条（原始 150 MB）只落盘 0.01 MB。也就是说**进程崩溃就丢全部进度**。

    修复：每 `flush_every` 条调用 `flush(FLUSH_FRAME)` 强制落盘。
    代价是文件里会有多个 frame，读取端必须 `read_across_frames=True`。
    """

    def __init__(self, out_dir: str | Path, split: str,
                 shard_size: int = DEFAULT_SHARD_SIZE,
                 level: int = DEFAULT_LEVEL,
                 validate: bool = True,
                 flush_every: int = DEFAULT_FLUSH_EVERY):
        if split not in SPLITS:
            raise IOError_(f"split 必须是 {SPLITS} 之一，得到 {split!r}")
        if shard_size <= 0:
            raise IOError_("shard_size 必须为正")
        if flush_every <= 0:
            raise IOError_("flush_every 必须为正")

        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_size = shard_size
        self.level = level
        self.validate = validate
        self.flush_every = flush_every

        self._idx = 0
        self._count_in_shard = 0
        self._total = 0
        self._shards_created = 0      # ★ 实际创建过的分片数（含已关闭）
        self._since_flush = 0         # 距上次落盘的条数
        self._f = None
        self._zw = None
        # ★ write_checksum：让截断/损坏的文件在读取时报错，
        #   而不是静默返回 0 条（审计 I4 发现的隐患）
        self._cctx = zstd.ZstdCompressor(level=level, write_checksum=True)

    # -- 内部 --------------------------------------------------------------
    def _open_shard(self):
        self._close_shard()
        p = shard_path(self.out_dir, self.split, self._idx)
        self._f = open(p, "wb")
        self._zw = self._cctx.stream_writer(self._f)
        self._count_in_shard = 0
        self._shards_created += 1

    def _close_shard(self):
        """关闭分片。关闭前写一行 trailer 记录本分片条数。

        ★ trailer 的作用（审计 I4）：
          zstd 流被截断时 `stream_reader` 会**静默返回部分数据而不报错**。
          写完数据后追加 `{"_trailer":{"records":N}}`，读取时若找不到 trailer
          或条数不符，就能确定文件不完整——而且这是**文件自包含**的检查，
          不依赖外部 index.json。
        """
        if self._zw is not None:
            # ★ trailer 写入失败绝不能吞（2026-11-30 审计）：
            #   原实现 `except Exception: pass` 会让「trailer 没写进去」
            #   这件事完全无声——而这个分片之后会被 strict 读判为损坏，
            #   等到读的时候才发现，已经查不出是哪一步出的问题。
            #   这里让它抛出，配合 write_checksum 让坏文件尽早暴露。
            trailer = {"_trailer": {"records": self._count_in_shard}}
            self._zw.write(
                json.dumps(trailer, separators=(",", ":")).encode("utf-8"))
            self._zw.write(b"\n")
            try:
                self._zw.close()
            finally:
                self._zw = None
        self._since_flush = 0
        if self._f is not None:
            try:
                self._f.close()
            finally:
                self._f = None

    # -- 公共 --------------------------------------------------------------
    def write(self, rec: Dict[str, Any]) -> None:
        if self.validate:
            problems = validate_record(rec)
            if problems:
                raise IOError_(
                    f"记录 {rec.get('chain_id')!r} 校验失败: " + "; ".join(problems))

        if self._zw is None:
            self._open_shard()

        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        self._zw.write(line.encode("utf-8"))
        self._zw.write(b"\n")

        self._count_in_shard += 1
        self._total += 1
        self._since_flush += 1

        # ★ 定期落盘：不这么做的话 close() 之前数据都在 zstd 内部缓冲里，
        #   进程崩溃会丢掉全部进度（实测 5 万条 150 MB 只落盘 0.01 MB）
        if self._since_flush >= self.flush_every:
            # ★ flush 失败必须暴露（2026-11-30 审计）：
            #   原实现 `except Exception: pass` 会让「落盘失败」无声通过，
            #   之后进程崩掉就真丢数据了，而调用方完全不知道。
            #   磁盘满 / 句柄失效都属于必须立刻中止的错误。
            self._zw.flush(zstd.FLUSH_FRAME)
            if self._f is not None:
                self._f.flush()
            self._since_flush = 0

        if self._count_in_shard >= self.shard_size:
            self._idx += 1
            self._close_shard()

    def close(self) -> Dict[str, int]:
        """关闭并返回统计。

        ★ shards 用 _shards_created 而非 _idx+1（审计 I1）：
          写完正好填满一个分片时，_idx 已自增但**没有创建新文件**，
          用 _idx+1 会多报一个。
        """
        self._close_shard()
        self._write_index()
        return {"records": self._total, "shards": self._shards_created}

    # -- 索引（审计 I4 / I5）----------------------------------------------
    def _write_index(self) -> None:
        """写 `{split}.index.json`：每个分片的记录数 + 重复 chain_id 报告。

        为什么需要（审计 I4）：zstd 流被截断时，`stream_reader` 可能
        **静默返回空或部分数据而不报错**。有了索引就能在读取时比对数量。

        顺带做重复 chain_id 检测（审计 I5）——写入时无法全局去重，
        只能在收尾时扫一遍并如实报告。
        """
        per_shard: List[Dict[str, Any]] = []
        seen: Dict[str, int] = {}
        dups: Dict[str, int] = {}
        for p in list_shards(self.out_dir, self.split):
            try:
                n = 0
                for rec in read_shard(p):
                    n += 1
                    cid = rec.get("chain_id")
                    if isinstance(cid, str):
                        if cid in seen:
                            dups[cid] = dups.get(cid, 1) + 1
                        else:
                            seen[cid] = 1
            except Exception:
                n = -1
            per_shard.append({
                "file": p.name,
                "bytes": p.stat().st_size,
                "records": n,
            })
        idx = {
            "split": self.split,
            "total_records": sum(x["records"] for x in per_shard if x["records"] > 0),
            "shards": per_shard,
            "duplicate_chain_ids": len(dups),
            "duplicate_examples": sorted(dups.items(), key=lambda x: -x[1])[:5],
        }
        with open(self.out_dir / f"{self.split}.index.json", "w",
                  encoding="utf-8") as f:
            json.dump(idx, f, ensure_ascii=False, indent=2)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------
def read_shard(path: str | Path,
               expect_records: Optional[int] = None,
               strict: bool = True) -> Iterator[Dict[str, Any]]:
    """逐行读取一个分片。

    Args:
        expect_records: 若给出，额外与这个数比对
        strict: True（默认）时要求文件末尾有 trailer 且条数匹配。
                这是发现截断的唯一可靠手段——zstd 被截断时不会报错。

    文件格式：每行一个 JSON 记录，最后一行是 `{"_trailer":{"records":N}}`。
    """
    dctx = zstd.ZstdDecompressor()
    p = Path(path)
    if not p.exists():
        raise IOError_(f"分片不存在: {p}")

    n = 0
    trailer_n: Optional[int] = None
    # ★ 抢救模式必须显式处理 zstd 的静默失败（2026-11-30 审计）
    #
    #   实测 zstd 的行为：
    #     - 单帧文件被截断 → stream_reader 静默返回 0 字节（不抛异常！）
    #     - 多帧文件被截断 → stream_reader 返回前面完整帧的数据，
    #                        最后一个坏帧直接跳过
    #
    #   我们的写入端每 2000 条 flush 一次，所以**正常文件都是多帧**，
    #   截断时能救回前面所有完整帧。但原代码用 TextIOWrapper 包了一层层，
    #   底层错误被吞掉，导致「截断后读 0 条」却不报错——
    #   使用者以为抢救成功，实际什么都没有。
    read_error: Optional[str] = None
    buf = b""

    with open(p, "rb") as f:
        try:
            with dctx.stream_reader(f, read_across_frames=True) as r:
                # 直接读字节再自己切行，避免 TextIOWrapper 吞错
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        raw = raw.strip()
                        if not raw:
                            continue
                        try:
                            rec = json.loads(raw.decode("utf-8"))
                        except (json.JSONDecodeError, UnicodeDecodeError) as e:
                            raise IOError_(
                                f"{p.name} 第 {n + 1} 条记录解析失败: {e}")
                        if isinstance(rec, dict) and "_trailer" in rec:
                            tr = rec["_trailer"]
                            trailer_n = (tr.get("records")
                                         if isinstance(tr, dict) else None)
                            continue
                        n += 1
                        yield rec
        except (zstd.ZstdError, IOError, OSError) as e:
            read_error = f"{type(e).__name__}: {str(e)[:100]}"

    # 处理最后一段没有换行结尾的数据
    if buf.strip():
        try:
            rec = json.loads(buf.strip().decode("utf-8"))
            if not (isinstance(rec, dict) and "_trailer" in rec):
                n += 1
                yield rec
        except Exception:
            read_error = read_error or "末尾有不完整记录"

    if read_error is not None:
        # 救回了数据就告诉调用方损失了多少；一条都没救回就必须报错
        if n == 0:
            raise IOError_(
                f"{p.name} 读取失败且**未救回任何记录**：{read_error}")
        warnings.warn(
            f"{p.name} 读取中途出错（已救回 {n} 条）：{read_error}",
            RuntimeWarning, stacklevel=2)

    if strict:
        if read_error is not None:
            raise IOError_(
                f"{p.name} 读取出错（strict 模式要求完整）：{read_error}")
        if trailer_n is None:
            raise IOError_(
                f"{p.name} 缺少 trailer（文件被截断或不是本格式）")
        if trailer_n != n:
            raise IOError_(
                f"{p.name} 条数不符：trailer 说 {trailer_n}，实际 {n}"
                f"（文件可能被截断）")
    if expect_records is not None and n != expect_records:
        raise IOError_(
            f"{p.name} 与索引不符：索引说 {expect_records} 条，实际 {n} 条")


def load_index(out_dir: str | Path, split: str) -> Optional[Dict[str, Any]]:
    """读取 split 的索引；不存在返回 None。"""
    p = Path(out_dir) / f"{split}.index.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def read_split(out_dir: str | Path, split: str,
               check_index: bool = True) -> Iterator[Dict[str, Any]]:
    """按分片顺序流式读取整个 split。

    check_index=True 时（默认），若存在索引则逐分片校验记录数，
    能发现被截断的文件（审计 I4）。
    """
    shards = list_shards(out_dir, split)
    if not shards:
        raise IOError_(f"{out_dir} 下没有 {split} 分片")

    counts: Dict[str, int] = {}
    if check_index:
        idx = load_index(out_dir, split)
        if idx:
            counts = {x["file"]: x["records"] for x in idx.get("shards", [])}

    for p in shards:
        exp = counts.get(p.name)
        yield from read_shard(p, expect_records=exp if exp is not None else None)


def iter_all(out_dir: str | Path) -> Iterator[Dict[str, Any]]:
    """读取全部 split。"""
    for s in SPLITS:
        if list_shards(out_dir, s):
            for rec in read_split(out_dir, s):
                yield rec


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------
def scan(out_dir: str | Path, limit: Optional[int] = None) -> Dict[str, Any]:
    """扫描所有分片，统计基本情况。用于快速检查数据是否完整。"""
    out: Dict[str, Any] = {"splits": {}, "total": 0}
    for s in SPLITS:
        shards = list_shards(out_dir, s)
        if not shards:
            continue
        n = 0
        steps = 0
        status: Dict[str, int] = {}
        kinds: Dict[str, int] = {}
        for rec in read_split(out_dir, s, check_index=True):
            n += 1
            steps += len(rec.get("deltas") or [])
            st = rec.get("status", "?")
            status[st] = status.get(st, 0) + 1
            for d in rec.get("deltas") or []:
                k = d.get("kind", "?")
                kinds[k] = kinds.get(k, 0) + 1
            if limit and n >= limit:
                break
        idx = load_index(out_dir, s) or {}
        out["splits"][s] = {
            "shards": len(shards), "records": n, "steps": steps,
            "status": status, "kinds": kinds,
            "index_total": idx.get("total_records"),
            "duplicate_chain_ids": idx.get("duplicate_chain_ids", 0),
        }
        out["total"] += n
    return out
