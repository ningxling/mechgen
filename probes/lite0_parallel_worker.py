# -*- coding: utf-8 -*-
"""受约束的 Lite-0 mod-N 续跑原型。

只组合原 probe 与流式 selector；不包含候选生成、Ranker 或化学规则的替代实现。
所有输出强制位于 ROOT/.tmp/lite0_parallel_*。single-index 模式中的 worker-id
只是控制面对照标签，选择始终是 limit=1,stride=1,start=index。
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes import lite0_stream_select as stream
from probes import probe_p3_lite0_score_first as core_probe
from mechgen.p3 import candidate as K, coverage_beam as CB

CACHE_SIZE = 41745
MEMORY_LIMIT_GB = 1.75
CONTROL_NATIVE_PER_WORKER = 2
CONTROL_APPLY_FIRST_PER_WORKER = 4
FORBIDDEN_FORWARDED = {
    "--cache-size", "--limit", "--stride", "--native-checks",
    "--apply-first-checks", "--out", "--resume", "--overwrite",
}


def _artifact(path, suffix):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    expected_parent = (ROOT / ".tmp").resolve()
    if p.parent != expected_parent or not p.name.startswith("lite0_parallel_"):
        raise ValueError(f"输出必须是 .tmp/lite0_parallel_*: {p}")
    if suffix and p.suffix != suffix:
        raise ValueError(f"输出后缀必须为 {suffix}: {p}")
    return p


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _plain(value):
    """稳定且显式保留 float 位模式的哈希编码；不修改被编码对象。"""
    if isinstance(value, float):
        return {"float_hex": value.hex()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (tuple, list)):
        return [_plain(x) for x in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"签名哈希不支持类型: {type(value).__name__}")


def _hash_obj(value):
    payload = json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _completed_payload(completed):
    return [{
        "eids": list(x.eids), "raw_sum": x.raw_sum, "raw_mean": x.raw_mean,
        "delta_key": K.canonical_delta_key(x.delta),
    } for x in completed]


def _candidate_payload(candidates):
    out = []
    for c in candidates:
        if not c.valid or c.next_state is None:
            raise AssertionError("原 probe 的 final pool 出现无效候选")
        out.append({
            "next_state_signature": c.next_state.signature(),
            "delta_key": K.canonical_delta_key(c.delta),
            "source": c.source,
        })
    return out


def _install_signature_trace(trace):
    """只读哈希观察器；调用和返回均委托原 CB 函数。"""
    originals = {name: getattr(CB, name) for name in
                 ("coverage_beam", "_prepare_completed", "_finalize_from_completed")}

    @functools.wraps(originals["coverage_beam"])
    def beam(edits, g_t, cur_keys, *args, **kwargs):
        states, payloads = originals["coverage_beam"](
            edits, g_t, cur_keys, *args, **kwargs)
        source = {"graph_signature": g_t.signature(), "cur_keys": cur_keys,
                  "edits": edits}
        trace.append({
            "event": "coverage_beam", "source_sha256": _hash_obj(source),
            "graph_signature": g_t.signature(),
            "edit_count": len(edits), "prefix_states": len(states),
            "states_sha256": _hash_obj(states),
        })
        return states, payloads

    @functools.wraps(originals["_prepare_completed"])
    def prepare(all_states, payloads, edits, g_t, *args, **kwargs):
        completed = originals["_prepare_completed"](
            all_states, payloads, edits, g_t, *args, **kwargs)
        trace.append({
            "event": "prepare_completed", "states_sha256": _hash_obj(all_states),
            "completed_sha256": _hash_obj(_completed_payload(completed)),
            "completed_unique": len(completed),
        })
        return completed

    @functools.wraps(originals["_finalize_from_completed"])
    def finalize(completed, g_t, cur_keys, max_pool, complete_mode,
                 apply_first, *args, **kwargs):
        candidates = originals["_finalize_from_completed"](
            completed, g_t, cur_keys, max_pool, complete_mode, apply_first,
            *args, **kwargs)
        payload = _candidate_payload(candidates)
        trace.append({
            "event": "finalize", "complete_mode": complete_mode,
            "apply_first": bool(apply_first),
            "graph_signature": g_t.signature(),
            "completed_sha256": _hash_obj(_completed_payload(completed)),
            "candidate_n": len(candidates),
            "candidate_sha256": _hash_obj(payload),
            "state_signature_sha256": _hash_obj(
                [x["next_state_signature"] for x in payload]),
            "delta_key_sha256": _hash_obj([x["delta_key"] for x in payload]),
        })
        return candidates

    CB.coverage_beam = beam
    CB._prepare_completed = prepare
    CB._finalize_from_completed = finalize
    return originals


def _json_line(raw, where):
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"非法JSON {where}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSONL行必须是object: {where}")
    return value


def partition_parent(parent_path, output_progress, worker_id, num_workers,
                     expected_cache_size=CACHE_SIZE, require_full_val=True):
    """流式验证连续父进度，仅复制该mod类原始行；只容忍无换行的末尾partial。"""
    parent = Path(parent_path).resolve()
    output = _artifact(output_progress, ".jsonl")
    if output.exists():
        raise FileExistsError(f"拒绝覆盖worker进度: {output}")
    if parent == output:
        raise ValueError("parent与worker输出不得相同")
    if not 0 <= worker_id < num_workers:
        raise ValueError("worker_id必须在[0,num_workers)")

    before = parent.stat()
    source_hash = hashlib.sha256()
    complete_hash = hashlib.sha256()
    copied_hash = hashlib.sha256()
    copied_raw = []
    copied_obj = []
    expected_index = 0
    header = None
    parent_config = None
    partial = None
    line_no = 0
    with open(parent, "rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                break
            line_no += 1
            source_hash.update(raw)
            unterminated = not raw.endswith(b"\n")
            try:
                obj = _json_line(raw, f"{parent}:{line_no}")
            except ValueError as exc:
                if unterminated:
                    partial = {"line": line_no, "bytes": len(raw),
                               "raw_sha256": hashlib.sha256(raw).hexdigest(),
                               "parse_error": str(exc), "discarded": True}
                    break
                raise ValueError(f"仅允许最后一个无换行行partial；拒绝: {exc}") from exc
            complete_hash.update(raw)
            if line_no == 1:
                header = obj
                if obj.get("type") != "config" or not isinstance(obj.get("config"), dict):
                    raise ValueError("parent首行必须是config")
                parent_config = obj["config"]
                n = parent_config.get("cache_size")
                if parent_config.get("stride") != 1 or parent_config.get("limit") != n:
                    raise ValueError("parent必须是stride=1/limit=cache_size的顺序全量配置")
                if require_full_val and n != CACHE_SIZE:
                    raise ValueError(f"真实parent cache_size必须为{CACHE_SIZE}")
                if expected_cache_size is not None and n != expected_cache_size:
                    raise ValueError("parent cache_size与调用预期不一致")
                continue
            cache_index = obj.get("cache_index")
            if cache_index != expected_index or obj.get("sample_i") != expected_index:
                raise ValueError(
                    f"parent必须连续且sample_i=cache_index: 期待{expected_index}, 行{line_no}={obj}")
            expected_index += 1
            if cache_index % num_workers == worker_id:
                # 保留完整历史JSON文本；仅给合法的末尾无换行行补记录分隔符。
                record = raw if raw.endswith(b"\n") else raw + b"\n"
                copied_raw.append(record)
                copied_obj.append(obj)
                copied_hash.update(record)

    if header is None or parent_config is None:
        raise ValueError("空parent或缺config")
    # 从0连续的前缀必须已经覆盖全局0..15控制样本。
    if expected_index < 16:
        raise ValueError(f"parent完整前缀只有{expected_index}行，未覆盖0..15控制样本")
    native_n = sum(x.get("native_signatures_equal") is True for x in copied_obj)
    apply_n = sum(x.get("apply_first_signatures_equal") is True for x in copied_obj)
    if native_n != CONTROL_NATIVE_PER_WORKER or apply_n != CONTROL_APPLY_FIRST_PER_WORKER:
        raise ValueError(f"mod控制样本数错误: native={native_n}, apply_first={apply_n}")

    cache_size = int(parent_config["cache_size"])
    worker_limit = (cache_size - worker_id + num_workers - 1) // num_workers
    worker_config = dict(parent_config)
    worker_config["limit"] = worker_limit
    worker_config["stride"] = num_workers
    config_raw = (json.dumps({"type": "config", "config": worker_config},
                             ensure_ascii=False) + "\n").encode("utf-8")
    after = parent.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("partition期间parent发生变化；拒绝混用快照，未写worker进度")

    output.write_bytes(config_raw + b"".join(copied_raw))
    return {
        "parent_path": str(parent), "opened_parent_mode": "rb",
        "parent_size": before.st_size, "parent_mtime_ns": before.st_mtime_ns,
        "parent_sha256_including_partial": source_hash.hexdigest(),
        "complete_prefix_sha256": complete_hash.hexdigest(),
        "parent_snapshot_stable_during_partition": True,
        "parent_rows_complete": expected_index,
        "partial_tail": partial,
        "worker_id": worker_id, "num_workers": num_workers,
        "worker_config": worker_config, "copied_rows": len(copied_raw),
        "copied_rows_sha256": copied_hash.hexdigest(),
        "first_copied_cache_index": copied_obj[0]["cache_index"] if copied_obj else None,
        "last_copied_cache_index": copied_obj[-1]["cache_index"] if copied_obj else None,
        "native_control_rows": native_n, "apply_first_control_rows": apply_n,
        "output_progress": str(output),
        "history_rows_byte_preserved_except_config_and_partial_tail": True,
    }


def _check_single_result(result, index, trace):
    if result["n"] != 1 or result["selection"]["start"] != index:
        raise AssertionError("single-index selection/start不符")
    if result["selection"]["stride"] != 1 or result["config"]["limit"] != 1:
        raise AssertionError("single-index config不是limit=1/stride=1")
    prepares = [x for x in trace if x["event"] == "prepare_completed"]
    finals = [x for x in trace if x["event"] == "finalize"]
    beams = [x for x in trace if x["event"] == "coverage_beam"]
    if len(beams) != 1 or len(prepares) != 1 or len(finals) != 3:
        raise AssertionError("single-index预期beam1/prepare1/finalize raw+model+replay=3")
    if [x["complete_mode"] for x in finals] != ["raw_mean", "model", "model"]:
        raise AssertionError("finalize调用序列不符")
    if any(x["completed_sha256"] != prepares[0]["completed_sha256"] for x in finals):
        raise AssertionError("raw/model/replay不是同一completed源")
    if finals[1]["candidate_sha256"] != finals[2]["candidate_sha256"]:
        raise AssertionError("model/replay candidate签名不一致")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int)
    ap.add_argument("--worker-id", type=int)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--resume-parent")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile-out", required=True)
    args, forwarded = ap.parse_known_args(argv)
    for token in forwarded:
        if token.split("=", 1)[0] in FORBIDDEN_FORWARDED:
            raise ValueError(f"该参数由wrapper强制设置或禁止: {token}")
    out = _artifact(args.out, ".json")
    profile_out = _artifact(args.profile_out, ".json")
    if out == profile_out:
        raise ValueError("out与profile-out不得相同")
    progress = out.with_suffix(".jsonl")
    if args.num_workers <= 0:
        raise ValueError("num-workers必须>0")

    single = args.index is not None
    if single:
        if not 0 <= args.index < CACHE_SIZE:
            raise ValueError("index超出full val")
        if args.resume or args.resume_parent:
            raise ValueError("single-index原子检查不启用resume")
        if args.worker_id is not None and not 0 <= args.worker_id < args.num_workers:
            raise ValueError("worker-id非法")
        worker_id = args.worker_id if args.worker_id is not None else args.index % args.num_workers
        start, stride, limit = args.index, 1, 1
        native_checks = apply_first_checks = 0
        mode = "single_index_atomic"
        if out.exists() or progress.exists() or profile_out.exists():
            raise FileExistsError("single-index要求全新输出路径")
    else:
        if args.worker_id is None or not 0 <= args.worker_id < args.num_workers:
            raise ValueError("worker模式要求合法--worker-id")
        if not args.resume:
            raise ValueError("本续跑原型禁止从头启动worker；必须--resume")
        worker_id = args.worker_id
        start, stride = worker_id, args.num_workers
        limit = (CACHE_SIZE - start + stride - 1) // stride
        native_checks, apply_first_checks = 2, 4
        mode = "mod_worker_resume"
        if not args.resume_parent and not progress.exists():
            raise FileNotFoundError("worker续跑需要--resume-parent或既有worker progress")

    forced = ["--out", str(out), "--cache-size", str(CACHE_SIZE),
              "--limit", str(limit), "--stride", str(stride),
              "--native-checks", str(native_checks),
              "--apply-first-checks", str(apply_first_checks)]
    if args.resume:
        forced.append("--resume")
    core_argv = forced + forwarded
    t0 = time.perf_counter()
    profile = {
        "pid": os.getpid(), "mode": mode,
        "actual_parameters": {
            "index": args.index, "worker_id": worker_id,
            "num_workers": args.num_workers, "start": start,
            "limit": limit, "stride": stride, "native_checks": native_checks,
            "apply_first_checks": apply_first_checks,
            "per_worker_memory_limit_gb": MEMORY_LIMIT_GB,
            "single_index_worker_id_is_control_metadata_only": single,
            "core_argv": core_argv,
        },
        "per_worker_memory_limit_gb": MEMORY_LIMIT_GB,
        "worker_sha256": _sha_file(__file__),
        "original_probe_sha256": _sha_file(core_probe.__file__),
        "stream_selector_sha256": _sha_file(stream.__file__),
        "coverage_beam_sha256": _sha_file(CB.__file__),
        "selector_patch": "assert incoming start==0; replace with effective start; restore in finally",
        "memory_samples": [], "success": False,
    }
    trace = []
    selector_original = core_probe._select_records
    trace_originals = None

    def checked_select(cache, cache_size, incoming_limit, incoming_stride, incoming_start):
        if incoming_start != 0:
            raise AssertionError("原probe选择器起点契约改变")
        if (cache_size, incoming_limit, incoming_stride) != (CACHE_SIZE, limit, stride):
            raise AssertionError("core config与wrapper选择配置不一致")
        return stream.select_records(
            cache, cache_size, incoming_limit, incoming_stride, start,
            limit_gb=MEMORY_LIMIT_GB, audit_every=256,
            on_progress=profile["memory_samples"].append)

    try:
        profile["initial"] = stream.process_memory(MEMORY_LIMIT_GB)
        if args.resume_parent:
            if not single:
                profile["parent_partition"] = partition_parent(
                    args.resume_parent, progress, worker_id, args.num_workers)
        elif args.resume:
            profile["existing_worker_progress_sha256_before"] = _sha_file(progress)

        core_probe._select_records = checked_select
        if single:
            trace_originals = _install_signature_trace(trace)
        core_probe.main(core_argv)
        result = json.loads(out.read_text(encoding="utf-8"))
        profile["core_config"] = result["config"]
        profile["selection"] = result["selection"]
        if single:
            profile["signature_trace"] = trace
            _check_single_result(result, args.index, trace)
            profile["signature_scope"] = (
                "graph/edit/state/completed/next-state/delta signatures and float.hex source states; "
                "not a bitwise comparison of every activation or timing field")
        else:
            if result["config"]["limit"] != limit or result["config"]["stride"] != stride:
                raise AssertionError("worker header limit/stride错误")
            if result["selection"]["start"] != worker_id:
                raise AssertionError("worker selection start错误")
        profile["success"] = True
    except Exception as exc:
        profile["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if trace_originals is not None:
            for name, fn in trace_originals.items():
                setattr(CB, name, fn)
        core_probe._select_records = selector_original
        profile["runtime_function_pointers_restored"] = (
            core_probe._select_records is selector_original and
            (trace_originals is None or all(
                getattr(CB, name) is fn for name, fn in trace_originals.items())))
        profile["final"] = stream.process_memory(MEMORY_LIMIT_GB)
        profile["seconds"] = round(time.perf_counter() - t0, 3)
        samples = [profile["initial"], profile["final"]]
        samples.extend(x["memory"] for x in profile["memory_samples"])
        profile["peak_working_set_mb"] = max(x["peak_working_set_mb"] for x in samples)
        profile_out.write_text(json.dumps(profile, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    print(json.dumps({"parallel_wrapper_profile": str(profile_out),
                      "peak_working_set_mb": profile["peak_working_set_mb"],
                      "success": profile["success"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
