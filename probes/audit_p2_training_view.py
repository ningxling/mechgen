# -*- coding: utf-8 -*-
"""P2 阶段 4 training_view v2 的持久对抗测试。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2 import training_view as V

DATA = ROOT / "data" / "flower"


def main():
    checks = []

    def check(name, fn):
        try:
            fn()
            checks.append((name, True, ""))
            print(f"  [OK] {name}")
        except Exception as e:
            checks.append((name, False, str(e)))
            print(f"  [FAIL] {name}: {e}")
            traceback.print_exc()

    with tempfile_root() as root:
        m = V.build(DATA, root, splits=("val",), limit_chains=8)
        info = m["splits"]["val"]

        def counts_and_verify():
            assert info["chains"] == 8 and info["steps"] == 16, info
            out = V.verify_view(DATA, root, "val", allow_partial=True, progress_every=0)
            assert out["pairs"] == 16 and out["expect_ok"] == 16
            assert out["terminal_ok"] == 8 and out["bad"] == 0
        check("小样本构建与独立 expect/终点验证", counts_and_verify)

        def streaming_verify_without_context_dict():
            original_read_contexts = V.read_contexts

            def forbidden_read_contexts(*args, **kwargs):
                raise AssertionError("verify_view 不得调用全量 read_contexts")

            V.read_contexts = forbidden_read_contexts
            try:
                out = V.verify_view(DATA, root, "val", allow_partial=True,
                                    progress_every=0)
                assert out["contexts"] == 8 and out["pairs"] == 16
                assert out["terminal_ok"] == out["terminal_ok_expected"] == 8
                limited = V.verify_view(DATA, root, "val", allow_partial=True,
                                        max_pairs=3, progress_every=0)
                assert limited["pairs"] == 3 and limited["contexts"] == 8
                assert "terminal_ok_expected" not in limited
            finally:
                V.read_contexts = original_read_contexts
        check("verify_view 同步流式且禁止全量 contexts 字典",
              streaming_verify_without_context_dict)

        def shared_context():
            seen = defaultdict(list)
            for p in V.iter_pairs(root, DATA, "val", allow_partial=True):
                seen[p["chain_id"]].append(p)
            assert len(seen) == 8 and sum(map(len, seen.values())) == 16
            for cid, pairs in seen.items():
                assert pairs[0]["step"] == 0
                assert [x["step"] for x in pairs] == list(range(len(pairs)))
                refs = [id(x["context"]) for x in pairs]
                assert len(set(refs)) == 1, "同一链上下文被重复复制"
                target = pairs[0]["context"]["target_graph"]
                initial = pairs[0]["context"]["initial_graph"]
                assert target and initial
                assert pairs[0]["context"]["target_scope"] == "full_state"
                assert pairs[0]["context"]["conditions"]["availability"] == "unknown"
        check("逐步连续、上下文按链共享且含条件语义", shared_context)

        def partial_guard():
            try:
                next(V.iter_pairs(root, DATA, "val"))
            except V.ViewError as e:
                assert "部分缓存" in str(e)
            else:
                raise AssertionError("partial cache 未被拒绝")
            assert sum(1 for _ in V.iter_pairs(root, DATA, "val", allow_partial=True)) == 16
        check("limit_chains 部分缓存默认不可用于训练", partial_guard)

        def source_hash_mtime():
            src = DATA / "val-00000.jsonl.zst"
            with tempfile_root() as d:
                dst = d / src.name
                shutil.copyfile(src, dst)
                shutil.copyfile(DATA / "val.index.json", d / "val.index.json")
                h1 = V.data_fingerprint(d)
                os.utime(dst, (1, 1))
                h2 = V.data_fingerprint(d)
                assert h1 == h2, "内容相同但 mtime 改变了指纹"
        check("源数据指纹不依赖文件 mtime", source_hash_mtime)

        def stale_manifest_reject():
            p = root / "manifest.json"
            m0 = json.loads(p.read_text(encoding="utf-8"))
            try:
                bad = dict(m0); bad["data_fingerprint"] = "0" * 64
                p.write_text(json.dumps(bad), encoding="utf-8")
                try:
                    next(V.iter_pairs(root, DATA, "val", allow_partial=True))
                except V.ViewError as e:
                    assert "hash 不匹配" in str(e)
                else:
                    raise AssertionError("旧缓存未被拒绝")
            finally:
                p.write_text(json.dumps(m0), encoding="utf-8")
        check("源 hash 不匹配时拒绝旧缓存", stale_manifest_reject)

        def version_reject():
            p = root / "manifest.json"
            m0 = json.loads(p.read_text(encoding="utf-8"))
            try:
                bad = dict(m0); bad["view_version"] = 1
                p.write_text(json.dumps(bad), encoding="utf-8")
                try:
                    V.read_contexts(root, DATA, "val", allow_partial=True)
                except V.ViewError as e:
                    assert "版本不兼容" in str(e)
                else:
                    raise AssertionError("v1 manifest 未被拒绝")
            finally:
                p.write_text(json.dumps(m0), encoding="utf-8")
        check("缓存版本不兼容时显式拒绝", version_reject)

        def deterministic_rebuild():
            first = []
            for p in V.iter_pairs(root, DATA, "val", allow_partial=True, attach_context=False):
                first.append((p["chain_id"], p["step"], p["expect"], p["kind"]))
            V.build(DATA, root, splits=("val",), limit_chains=8)
            second = [(p["chain_id"], p["step"], p["expect"], p["kind"])
                      for p in V.iter_pairs(root, DATA, "val", allow_partial=True, attach_context=False)]
            assert first == second
        check("重建后的训练步和校验值确定", deterministic_rebuild)

        def out_of_order_reject():
            path = root / "val" / "pairs-val-00000.jsonl.zst"
            records = list(V.read_shard(path, strict=True))
            pair_ij = None
            for i in range(len(records)):
                for j in range(i + 1, len(records)):
                    if records[i]["chain_id"] == records[j]["chain_id"]:
                        pair_ij = (i, j)
                        break
                if pair_ij:
                    break
            assert pair_ij, "测试数据没有同链两步"
            i, j = pair_ij
            records[i], records[j] = records[j], records[i]
            try:
                with V._writer(path) as w:
                    for rec in records:
                        w(rec)
                try:
                    V.verify_view(DATA, root, "val", allow_partial=True, progress_every=0)
                except V.ViewError as e:
                    assert "乱序" in str(e) or "跳步" in str(e) or "重复" in str(e)
                else:
                    raise AssertionError("乱序训练步未被拒绝")
            finally:
                # 恢复正确顺序，不能影响后续重建测试或外部缓存
                records[i], records[j] = records[j], records[i]
                with V._writer(path) as w:
                    for rec in records:
                        w(rec)
        check("乱序/跳步训练对被立即拒绝", out_of_order_reject)

    print("\n" + "=" * 68)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 68)
    return 0 if all(v for _, v, _ in checks) else 1


@contextmanager
def tempfile_root():
    import tempfile
    with tempfile.TemporaryDirectory(dir=r"D:\dsh vm工作区\.tmp", prefix="p2_view_") as td:
        yield Path(td)


if __name__ == "__main__":
    raise SystemExit(main())
