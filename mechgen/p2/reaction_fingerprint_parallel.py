# -*- coding: utf-8 -*-
"""阶段5并行版：Windows spawn + 文件交换的确定性反应指纹。

不修改 reaction_fingerprint.py；每个 worker 直接调用其中的
canonical_resonance_smiles 和 assign_split。mp.Pipe/Queue/Pool 在本机沙箱会
尝试创建命名管道而被拒，因此只用 spawn Process，结果通过 JSONL+zst part 与
JSON status 文件交换。

每个 split 的 selected context 先按 segment_chains（默认 2000）切成全局零基
半开区间，再以 ``index % workers`` 分配。每次只启动一个 (split, segment) 的
workers 个短命进程，全部 join 后才启动下一段，以进程退出作为内存硬边界。
所有 split/段的 part 都完成并核验后，主进程才按 (split 参数顺序,
context_index) 归并，生成与串行 build_assignments 同序、同字段的 assignments。

worker 使用有界 LRU .signature() 缓存加速。为使 cache_hits / canonical_calls /
resonance_changed / fallback 也与串行完全一致，part 暂存每次 initial/target
的图 signature 和诊断；主进程按上述顺序重放缓存计数，集合只存其 SHA-256
 digest，避免完整图 repr 字符串造成主进程内存无界增长。原始 worker 局部计数
仅放在 manifest.parallel.worker_stats，不与串行语义混用。

任何 worker 非零退出、缺 part/status、part 截断、记录缺号/重号都会中止。
故障时不会留下最终 assignments.jsonl.zst 或 manifest.json；诊断用 part 保留。
输出目录必须为空，默认输出也与正在运行的串行目录不同。
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mechgen.p2 import reaction_fingerprint as F
from mechgen.p2 import training_view as TV
from mechgen.p2.io import SPLITS, read_shard
from mechgen.p2.schema import dict_to_graph

PARALLEL_VERSION = "spawn-file-context-v1"
DEFAULT_OUT = ROOT / "data" / "fingerprint_split_parallel_v1"
SERIAL_OUT = ROOT / "data" / "fingerprint_split_v1"


def _atomic_json(path: Path, value: Dict[str, Any]) -> None:
    """完整写完后改名，避免主进程读到半个 status/failure 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
    os.replace(tmp, path)


def _part_paths(work: Path, split: str, segment: int,
                worker_id: int) -> Tuple[Path, Path, Path]:
    stem = work / f"{split}__seg{segment:04d}__worker-{worker_id:03d}"
    part = stem.with_suffix(".jsonl.zst")
    return (part,
            stem.with_suffix(".status.json"),
            stem.with_suffix(".failure.json"))


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """处理一个 (split, worker_id)；只通过文件给出结果，不使用 mp IPC。"""
    split = job["split"]
    segment = job["segment"]
    seg_start = job["seg_start"]
    seg_end = job["seg_end"]
    worker_id = job["worker_id"]
    workers = job["workers"]
    limit = job["limit_per_split"]
    if (not isinstance(segment, int) or segment < 0
            or not isinstance(seg_start, int) or not isinstance(seg_end, int)
            or seg_start < 0 or seg_start > seg_end):
        raise ValueError(f"非法 segment 范围: segment={segment}, [{seg_start}, {seg_end})")
    if not 0 <= worker_id < workers:
        raise ValueError(f"非法 worker_id/workers: {worker_id}/{workers}")
    if job.get("parallel_version") != PARALLEL_VERSION:
        raise ValueError("并行任务格式版本不匹配")

    # 内存优化（不改化学输出）：train 图几乎不重复（命中率~1%），缓存改为小容量
    # LRU，避免无界增长；part 仍逐条存真实 key/info，归并的全局计数不受影响。
    max_cache = int(job.get("max_cache", 2000))
    gc_every = int(job.get("gc_every", 50))
    cache: "OrderedDict[str, Tuple[str, Dict[str, Any]]]" = OrderedDict()
    worker_stats: Dict[str, Any] = {
        "split": split, "segment": segment, "worker_id": worker_id, "records": 0,
        "cache_hits": 0, "canonical_calls": 0,
        "resonance_changed": 0, "fallback": Counter(),
    }
    part_path = Path(job["part_path"])

    def canon(g) -> Tuple[str, str, Dict[str, Any]]:
        key = g.signature()
        if key in cache:
            cache.move_to_end(key)
            worker_stats["cache_hits"] += 1
            text, info = cache[key]
        else:
            # 唯一的化学计算入口：复用串行实现，不在并行版重写共振算法。
            text, info = F.canonical_resonance_smiles(g)
            cache[key] = (text, info)
            if max_cache > 0 and len(cache) > max_cache:
                cache.popitem(last=False)   # 释放最久未用条目
            worker_stats["canonical_calls"] += 1
            worker_stats["resonance_changed"] += bool(info.get("changed"))
            if info.get("fallback"):
                worker_stats["fallback"][info["fallback"]] += 1
        return text, key, info

    with TV._writer(part_path) as write:
        # 父进程已用 TV._validate_manifest 将源数据 hash 与视图绑定。
        # worker 只读这个已核验的 context 文件，避免每个进程重复哈希整个源数据。
        for index, ctx in enumerate(read_shard(job["context_path"], strict=True)):
            # seg_start/seg_end 是整个 split 的全局零基半开区间，已包含 limit。
            # 每个短命进程只把本段分配给本 worker 的链转成 Graph 并计算。
            if index < seg_start:
                continue
            if index >= seg_end:
                break
            if limit is not None and index >= limit:
                break
            if ctx.get("_type") != "chain_context_v2":
                raise ValueError("上下文类型错误")
            if index % workers != worker_id:
                continue
            initial = dict_to_graph(ctx["initial_graph"])
            target = dict_to_graph(ctx["target_graph"])
            si, ki, ii = canon(initial)
            st, kt, it = canon(target)
            payload = (si + "\n>>\n" + st).encode("utf-8")
            full = hashlib.sha256(payload).hexdigest()
            fp = full[:24]
            new = F.assign_split(fp)
            assignment = {
                "chain_id": ctx["chain_id"], "old_split": split,
                "new_split": new, "fingerprint": fp, "reaction_sha256": full,
            }
            # 以下两个私有字段只存在于 part；主进程重放串行缓存计数后丢弃。
            write({
                "context_index": index,
                "assignment": assignment,
                "canon": [[ki, ii], [kt, it]],
            })
            worker_stats["records"] += 1
            # RDKit 在 C++ 侧分配内存，Python gc 不计数，需主动定期回收循环引用，
            # 否则内存随链数线性上涨直至 OOM。纯内存操作，不改任何输出。
            if gc_every > 0 and worker_stats["records"] % gc_every == 0:
                gc.collect()
            if os.name == "nt":
                # 真正释放 CRT 已空闲堆页（不是 SetProcessWorkingSetSize 的伪降 RSS）。
                # gc 仍保持每50链；UCRT 每链归还空闲页可压住50链间隔内的 native 累积峰。
                # RDKit/C++ 的 free 不代表 Windows 立即归还 OS；分段退出仍是最终硬边界。
                ctypes.CDLL("ucrtbase")._heapmin()

    worker_stats["fallback"] = dict(worker_stats["fallback"])
    return worker_stats


def _worker_entry(job: Dict[str, Any]) -> None:
    """spawn 入口。失败文件尽力保留诊断，非零退出仍是最终失败判据。"""
    try:
        stats = _worker(job)
    except BaseException as exc:
        try:
            _atomic_json(Path(job["failure_path"]), {
                "status": "failed", "split": job["split"],
                "worker_id": job["worker_id"], "workers": job["workers"],
                "error_type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc(),
            })
        finally:
            raise
    status = dict(stats)
    status.update({
        "status": "ok", "workers": job["workers"],
        "seg_start": job["seg_start"], "seg_end": job["seg_end"],
        "parallel_version": PARALLEL_VERSION,
        "fingerprint_version": F.FINGERPRINT_VERSION,
        "split_version": F.SPLIT_VERSION,
        "part_path": job["part_path"],
        "part_bytes": Path(job["part_path"]).stat().st_size,
    })
    _atomic_json(Path(job["status_path"]), status)


def _run_jobs(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """逐 (split, segment) 启动一组短命进程；join 后才允许进入下一段。"""
    all_stats: List[Dict[str, Any]] = []
    group_order = list(dict.fromkeys(
        (job["split"], job["segment"]) for job in jobs))
    for split, segment in group_order:
        current = [job for job in jobs
                   if job["split"] == split and job["segment"] == segment]
        if not current:
            raise RuntimeError(f"空任务组: split={split} segment={segment}")
        workers = current[0]["workers"]
        if (len(current) != workers
                or {job["worker_id"] for job in current} != set(range(workers))
                or any(job["workers"] != workers for job in current)):
            raise RuntimeError(f"任务组必须有恰好 workers={workers} 个互异 worker")
        ctx = mp.get_context("spawn")
        procs: List[Tuple[Dict[str, Any], mp.Process]] = []
        try:
            for job in current:
                proc = ctx.Process(
                    target=_worker_entry, args=(job,),
                    name=f"fingerprint-{split}-seg{segment:04d}-{job['worker_id']}")
                proc.start()
                procs.append((job, proc))
        except BaseException:
            # 不 kill：让已经启动的本组 worker 自行收尾，然后明确失败，不启动下一段。
            for _job, proc in procs:
                proc.join()
            raise
        # 这是内存硬边界：所有本段进程退出并由 OS 回收后才启动下一段。
        for _job, proc in procs:
            proc.join()
        failed = [(job["worker_id"], proc.exitcode) for job, proc in procs
                  if proc.exitcode != 0]
        if failed:
            raise RuntimeError(
                f"split={split} segment={segment} worker 子进程失败 {failed}；"
                "已中止，不启动后续段，也不合并任何 part")
        for job in current:
            status_path = Path(job["status_path"])
            if not status_path.is_file():
                raise RuntimeError(f"worker 成功退出但缺 status: {status_path}")
            try:
                stat = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"worker status 不可读: {status_path}: {exc}") from exc
            all_stats.append(stat)
        for _job, proc in procs:
            proc.close()
    return all_stats


def _validate_parts(jobs: List[Dict[str, Any]], stats: List[Dict[str, Any]]
                    ) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    """合并前的完整性闸门；缺任何段的 part/status 都在创建最终文件前失败。"""
    if len(jobs) != len(stats):
        raise RuntimeError(f"part/status 数量不符: {len(jobs)} jobs, {len(stats)} stats")
    by_job: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for job in jobs:
        key = (job["split"], job["segment"], job["worker_id"])
        part = Path(job["part_path"])
        status = Path(job["status_path"])
        if not part.is_file():
            raise FileNotFoundError(f"缺 part 文件，拒绝合并: {part}")
        if not status.is_file():
            raise FileNotFoundError(f"缺 part status，拒绝合并: {status}")
        stat = json.loads(status.read_text(encoding="utf-8"))
        expected_fields = {
            "status": "ok", "split": job["split"], "segment": job["segment"],
            "seg_start": job["seg_start"], "seg_end": job["seg_end"],
            "worker_id": job["worker_id"], "workers": job["workers"],
            "parallel_version": PARALLEL_VERSION,
            "fingerprint_version": F.FINGERPRINT_VERSION,
            "split_version": F.SPLIT_VERSION, "part_path": str(part),
        }
        for field, expected in expected_fields.items():
            if stat.get(field) != expected:
                raise RuntimeError(
                    f"part status 字段 {field} 不匹配: {stat.get(field)!r} != {expected!r}")
        if not isinstance(stat.get("records"), int) or stat["records"] < 0:
            raise RuntimeError(f"part records 非法: {stat}")
        if part.stat().st_size != stat.get("part_bytes"):
            raise RuntimeError(f"part 大小与 status 不符: {part}")
        by_job[key] = stat
    if set(by_job) != {(j["split"], j["segment"], j["worker_id"]) for j in jobs}:
        raise RuntimeError("part 与 job 集合不一致，拒绝合并")
    return by_job


def _ordered_records(split_jobs: List[Dict[str, Any]],
                     by_job: Dict[Tuple[str, int, int], Dict[str, Any]]
                     ) -> Iterator[Dict[str, Any]]:
    """堆归并所有段，按全局 context_index 恢复连续的原上下文顺序。"""
    ordered_jobs = sorted(split_jobs, key=lambda j: (j["segment"], j["worker_id"]))
    iterators = []
    heap: List[Tuple[int, int, Dict[str, Any]]] = []
    for job in ordered_jobs:
        key = (job["split"], job["segment"], job["worker_id"])
        expected_records = by_job[key]["records"]
        # strict trailer + 独立条数校验；损坏 part 不允许救回半截数据。
        it = iter(read_shard(job["part_path"], expect_records=expected_records,
                             strict=True))
        pos = len(iterators)
        iterators.append((job, it))
        try:
            rec = next(it)
        except StopIteration:
            continue
        heapq.heappush(heap, (rec.get("context_index", -1), pos, rec))

    expected_index = 0
    while heap:
        index, pos, rec = heapq.heappop(heap)
        if index != expected_index:
            raise RuntimeError(
                f"context 序号缺失/重复/非整数: 期望 {expected_index}，实际 {index!r}")
        yield rec
        expected_index += 1
        job, it = iterators[pos]
        try:
            nxt = next(it)
        except StopIteration:
            continue
        heapq.heappush(heap, (nxt.get("context_index", -1), pos, nxt))


def _prepare(data_dir: Path, view_root: Path, out_dir: Path,
             splits: Sequence[str], limit_per_split: Optional[int], workers: int,
             segment_chains: int = 2000) -> Tuple[List[Dict[str, Any]], str]:
    """参数/输出隔离/源视图验证；此函数不在失败时创建输出目录。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0:
        raise ValueError(f"workers 必须是正整数，得到 {workers!r}")
    if (isinstance(segment_chains, bool) or not isinstance(segment_chains, int)
            or segment_chains <= 0):
        raise ValueError(f"segment_chains 必须是正整数，得到 {segment_chains!r}")
    if limit_per_split is not None:
        if (isinstance(limit_per_split, bool) or not isinstance(limit_per_split, int)
                or limit_per_split < 0):
            raise ValueError("limit_per_split 必须为 None 或非负整数")
    splits = tuple(splits)
    if not splits:
        raise ValueError("至少需要一个 split")
    if len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits):
        raise ValueError(f"splits 必须不重复且属于 {SPLITS}: {splits}")

    out = out_dir.resolve()
    protected = {data_dir.resolve(), view_root.resolve(), SERIAL_OUT.resolve()}
    if out in protected:
        raise ValueError(f"输出目录与源数据、源视图或串行正式输出冲突: {out}")
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"输出路径不是目录: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(f"输出目录非空，拒绝覆盖或混入 part: {out_dir}")

    data_fingerprint: Optional[str] = None
    descriptions = []
    for split in splits:
        manifest = TV._validate_manifest(view_root, data_dir, split)
        current_fp = manifest["data_fingerprint"]
        if data_fingerprint is None:
            data_fingerprint = current_fp
        elif current_fp != data_fingerprint:
            raise ValueError("各 split 的源数据 fingerprint 不一致")
        info = manifest["splits"][split]
        total = info["context_records"]
        if not isinstance(total, int) or total < 0:
            raise ValueError(f"split={split} context_records 非法: {total!r}")
        selected = total if limit_per_split is None else min(total, limit_per_split)
        descriptions.append((split, view_root / split / info["context_file"], total, selected))
    assert data_fingerprint is not None

    work = out_dir / "_parts"
    jobs: List[Dict[str, Any]] = []
    for split, context_path, total, selected in descriptions:
        # selected 已应用 limit_per_split；段边界始终是 split 的全局 context 序号。
        # 空选集也保留一组空 part，便于验证 count/trailer，不产生特殊合并分支。
        ranges = ([(0, 0, 0)] if selected == 0 else [
            (segment, start, min(start + segment_chains, selected))
            for segment, start in enumerate(range(0, selected, segment_chains))
        ])
        for segment, seg_start, seg_end in ranges:
            for worker_id in range(workers):
                part, status, failure = _part_paths(work, split, segment, worker_id)
                jobs.append({
                    "parallel_version": PARALLEL_VERSION,
                    "split": split, "segment": segment,
                    "seg_start": seg_start, "seg_end": seg_end,
                    "worker_id": worker_id, "workers": workers,
                    "limit_per_split": limit_per_split,
                    "context_path": str(context_path), "context_records": total,
                    "expected_selected": selected,
                    "part_path": str(part), "status_path": str(status),
                    "failure_path": str(failure),
                })
    return jobs, data_fingerprint


def _merge(jobs: List[Dict[str, Any]], stats: List[Dict[str, Any]],
           out_dir: Path, splits: Sequence[str], data_fingerprint: str,
           limit_per_split: Optional[int], verbose: bool) -> Dict[str, Any]:
    by_job = _validate_parts(jobs, stats)
    split_order = list(splits)
    for split in split_order:
        selected = sum(by_job[(split, j["segment"], j["worker_id"])]["records"]
                       for j in jobs if j["split"] == split)
        expected = next(j["expected_selected"] for j in jobs if j["split"] == split)
        if selected != expected:
            raise RuntimeError(
                f"split={split} part 总记录数 {selected} != 预期 {expected}，拒绝合并")

    stat = {
        "chains": 0, "matrix": Counter(), "fallback": Counter(),
        "cache_hits": 0, "canonical_calls": 0, "res_changed": 0,
        "partial": limit_per_split is not None,
    }
    cache_keys = set()
    chain_seen = set()
    fp_seen: Dict[str, set] = defaultdict(set)
    fp_chains: Dict[str, list] = defaultdict(list)

    # 所有 part 已通过上面的存在性/status/count 闸门，此后才创建最终 assignments。
    with TV._writer(out_dir / "assignments.jsonl.zst") as write:
        for split in split_order:
            current = [j for j in jobs if j["split"] == split]
            for rec in _ordered_records(current, by_job):
                assignment = rec.get("assignment")
                canon = rec.get("canon")
                if not isinstance(assignment, dict) or not isinstance(canon, list) or len(canon) != 2:
                    raise RuntimeError(f"part 记录结构非法: {rec}")
                cid = assignment.get("chain_id")
                if cid in chain_seen:
                    raise ValueError(f"chain_id 重复: {cid}")
                chain_seen.add(cid)
                old = assignment.get("old_split")
                fp = assignment.get("fingerprint")
                full = assignment.get("reaction_sha256")
                new = assignment.get("new_split")
                if old != split or not isinstance(full, str) or len(full) != 64:
                    raise RuntimeError(f"assignment 元数据非法: {assignment}")
                if fp != full[:24] or new != F.assign_split(fp):
                    raise RuntimeError(f"assignment 指纹/split 不一致: {assignment}")

                # 严格按串行 initial→target、链顺序重放全局 signature 缓存计数。
                for item in canon:
                    if not isinstance(item, list) or len(item) != 2:
                        raise RuntimeError(f"缓存诊断结构非法: {item}")
                    key, info = item
                    if not isinstance(key, str) or not isinstance(info, dict):
                        raise RuntimeError(f"缓存诊断键/info 非法: {item}")
                    # signature() 原文可达数 KB；成员判定只保留固定 32 字节 digest。
                    # part 仍保存原始 key，化学输出/访问顺序不变，避免主进程 O(N) 大字符串驻留。
                    key_digest = hashlib.sha256(key.encode()).digest()
                    if key_digest in cache_keys:
                        stat["cache_hits"] += 1
                    else:
                        cache_keys.add(key_digest)
                        stat["canonical_calls"] += 1
                        stat["res_changed"] += bool(info.get("changed"))
                        if info.get("fallback"):
                            stat["fallback"][info["fallback"]] += 1

                # 显式重建列，去掉 part 的 context_index/canon，字段与串行一致。
                write({"chain_id": cid, "old_split": split, "new_split": new,
                       "fingerprint": fp, "reaction_sha256": full})
                stat["chains"] += 1
                stat["matrix"][f"{split}->{new}"] += 1
                fp_seen[fp].add(split)
                if len(fp_chains[fp]) < 20:
                    fp_chains[fp].append(cid)
                if verbose and stat["chains"] % 10000 == 0:
                    print(f"  归并指纹 {stat['chains']:,} 链", flush=True)

    repeated = {fp: sorted(ids) for fp, ids in fp_seen.items() if len(ids) > 1}
    fp_chain_counts = Counter()
    for rec in read_shard(out_dir / "assignments.jsonl.zst", strict=True):
        fp_chain_counts[rec["fingerprint"]] += 1
    if sum(fp_chain_counts.values()) != stat["chains"]:
        raise RuntimeError("最终 assignments 复读条数与归并统计不符")
    report = {
        "fingerprint_version": F.FINGERPRINT_VERSION,
        "split_version": F.SPLIT_VERSION,
        "data_fingerprint": data_fingerprint,
        "chains": stat["chains"],
        "partial": stat["partial"],
        "matrix": dict(stat["matrix"]),
        "fallback": dict(stat["fallback"]),
        "cache_hits": stat["cache_hits"],
        "canonical_calls": stat["canonical_calls"],
        "resonance_changed": stat["res_changed"],
        "unique_fingerprints": len(fp_chain_counts),
        "chains_sharing_fingerprint": sum(n for n in fp_chain_counts.values() if n > 1),
        "fingerprint_groups_with_multiple_chains": sum(1 for n in fp_chain_counts.values() if n > 1),
        "fingerprints_crossing_original_splits": len(repeated),
        "cross_split_examples": [
            {"fingerprint": fp, "old_splits": sorted(repeated[fp]),
             "chain_ids": fp_chains[fp]} for fp in sorted(repeated)[:20]],
    }
    return report


def build_assignments(data_dir: Path, view_root: Path, out_dir: Path,
                      splits=("train", "val", "test"),
                      limit_per_split: Optional[int] = None,
                      workers: int = 4, segment_chains: int = 2000,
                      keep_parts: bool = False, verbose: bool = True) -> Dict[str, Any]:
    """并行构建与串行版等价的 assignments/manifest；失败不合并半截数据。"""
    data_dir, view_root, out_dir = Path(data_dir), Path(view_root), Path(out_dir)
    splits = tuple(splits)
    t0 = time.perf_counter()
    jobs, data_fingerprint = _prepare(
        data_dir, view_root, out_dir, splits, limit_per_split, workers,
        segment_chains)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_parts").mkdir()
    if verbose:
        print(f"  并行指纹：{len(jobs)} 个分段 spawn 任务；"
              f"每 segment 恰好 {workers} workers，segment_chains={segment_chains}",
              flush=True)
    stats = _run_jobs(jobs)
    if verbose:
        print("  所有 worker 成功；核验完整 part 后按原顺序归并", flush=True)
    report = _merge(jobs, stats, out_dir, splits, data_fingerprint,
                    limit_per_split, verbose)
    report["parallel"] = {
        "parallel_version": PARALLEL_VERSION,
        "workers": workers,
        "segment_chains": segment_chains,
        "segments_per_split": {
            split: len({job["segment"] for job in jobs if job["split"] == split})
            for split in splits},
        "jobs": len(jobs),
        "process_lifetime": "one (split, segment) group joined before the next group starts",
        "assignment_rule": "zero-based context_index % workers",
        "ordering": "split order, then zero-based context index",
        "counter_semantics": (
            "serial manifest counters replayed globally in serial order; "
            "worker_stats contain separate per-worker local-cache counts"
        ),
        "worker_stats": stats,
        "parts_kept": keep_parts,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    _atomic_json(out_dir / "manifest.json", report)

    if not keep_parts:
        # 最终文件和 manifest 均已完整；只清理本次新建目录，不触及串行输出。
        for job in jobs:
            for key in ("part_path", "status_path", "failure_path"):
                path = Path(job[key])
                if path.exists():
                    path.unlink()
        (out_dir / "_parts").rmdir()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="阶段5：并行反应指纹与哈希切分")
    ap.add_argument("--data", default=str(ROOT / "data" / "flower"))
    ap.add_argument("--view", default=str(TV.DEFAULT_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit-per-split", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--segment-chains", type=int, default=2000,
                    help="每个短命进程段覆盖的 split context 数；每段 join 后再启动下一段")
    ap.add_argument("--keep-parts", action="store_true",
                    help="成功后仍保留完整 part/status，供独立审计")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    report = build_assignments(
        Path(args.data), Path(args.view), Path(args.out),
        splits=tuple(args.splits), limit_per_split=args.limit_per_split,
        workers=args.workers, segment_chains=args.segment_chains,
        keep_parts=args.keep_parts, verbose=not args.quiet)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
