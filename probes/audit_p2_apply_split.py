# -*- coding: utf-8 -*-
"""指纹切分落盘的端到端对抗测试（真实小子集）。"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechgen.p2 import training_view as TV
from mechgen.p2 import reaction_fingerprint as F
from mechgen.p2 import apply_fingerprint_split as A
from mechgen.p2.io import ChainWriter, read_split
from mechgen.p2.io import list_shards

DATA = ROOT / "data" / "flower"
TMP = Path(r"D:\dsh vm工作区\.tmp")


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

    import tempfile
    with tempfile.TemporaryDirectory(dir=TMP, prefix="p2_split_") as td:
        td = Path(td)
        source = td / "source"
        source.mkdir()
        records = []
        no_graph = None
        for rec in read_split(str(DATA), "val"):
            if rec.get("graph0") and len(records) < 8:
                records.append(rec)
            elif not rec.get("graph0") and no_graph is None:
                no_graph = rec
            if len(records) == 8 and no_graph is not None:
                break
        assert len(records) == 8
        if no_graph is not None:
            records.append(no_graph)
        with ChainWriter(source, "val") as w:
            for rec in records:
                w.write(rec)
        view = td / "view"
        TV.build(source, view, splits=("val",))
        assign = td / "assign"
        F.build_assignments(source, view, assign, splits=("val",))
        out = td / "out"

        rep = A.apply_split(source, assign, out)

        def all_records_preserved():
            assert rep["unique_chains"] == len(records)
            assert sum(rep["counts"].values()) == len(records)
            assert rep["no_graph0"] == (1 if no_graph is not None else 0)
            assert rep["used_fingerprint_assignments"] == 8
        check("全部源链保留且 assignment 恰好使用一次", all_records_preserved)

        def metadata_correct():
            rows = [r for s in ("train", "val", "test") if list_shards(out, s)
                    for r in read_split(str(out), s)]
            assert len(rows) == len(records)
            assert len({r["chain_id"] for r in rows}) == len(rows)
            for r in rows:
                assert r["meta"]["split"] in ("train", "val", "test")
                assert r["provenance"]["source_split"] == "val"
                if r.get("graph0"):
                    fp = r["meta"]["fingerprint"]
                    assert len(fp) == 24
                    assert r["meta"]["split"] == F.assign_split(fp)
                    assert r["provenance"]["fingerprint_version"] == F.FINGERPRINT_VERSION
                else:
                    assert r["meta"]["fingerprint_status"] == "no_graph0"
        check("split/指纹/provenance/无图记录语义正确", metadata_correct)

        def output_verified():
            nonempty = []
            for s in ("train", "val", "test"):
                if not list_shards(out, s):
                    assert rep["counts"][s] == 0
                    continue
                nonempty.append(s)
                idx = json.loads((out / f"{s}.index.json").read_text(encoding="utf-8"))
                assert idx["duplicate_chain_ids"] == 0
                assert idx["total_records"] == rep["counts"][s]
            TV.build(out, td / "new_view", splits=tuple(nonempty))
            for s in nonempty:
                result = TV.verify_view(out, td / "new_view", s, progress_every=0)
                assert result["bad"] == 0
        check("输出索引与重切后的训练视图可重放", output_verified)

        def no_overwrite():
            try:
                A.apply_split(source, assign, out)
            except FileExistsError:
                pass
            else:
                raise AssertionError("非空输出目录被覆盖")
        check("非空输出目录 fail closed", no_overwrite)

        def tamper_reject():
            p = assign / "assignments.jsonl.zst"
            rows = list(F.read_shard(p, strict=True))
            original = rows[0]["new_split"]
            try:
                rows[0]["new_split"] = "test" if original != "test" else "train"
                with TV._writer(p) as w:
                    for row in rows:
                        w(row)
                try:
                    A.load_assignments(source, assign)
                except ValueError as e:
                    assert "重算不符" in str(e)
                else:
                    raise AssertionError("篡改 split 未拒绝")
            finally:
                rows[0]["new_split"] = original
                with TV._writer(p) as w:
                    for row in rows:
                        w(row)
        check("assignment 篡改被指纹重算拒绝", tamper_reject)

        def partial_reject():
            p = assign / "manifest.json"
            m = json.loads(p.read_text(encoding="utf-8"))
            try:
                m["partial"] = True
                p.write_text(json.dumps(m), encoding="utf-8")
                try:
                    A.load_assignments(source, assign)
                except ValueError as e:
                    assert "部分" in str(e)
                else:
                    raise AssertionError("partial assignment 未拒绝")
            finally:
                m["partial"] = False
                p.write_text(json.dumps(m), encoding="utf-8")
        check("部分 assignment 不可用于正式切分", partial_reject)

    print("\n" + "=" * 68)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 68)
    return 0 if all(v for _, v, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
