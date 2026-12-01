# -*- coding: utf-8 -*-
"""审查批次生成器的对抗测试。

默认在检查点 val 的前 250 条含图链上跑，避免依赖正在重建的工作目录。
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechgen.core as C
from mechgen.p2 import render_review_batch as R

DATA = ROOT / "data" / "checkpoints" / "pre_rebuild_v4" / "flower"


def cases():
    return list(R.eligible_cases(DATA, "val", limit_chains=250))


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

    pool = cases()

    def determinism():
        a, _ = R.select_cases(iter(pool), max_cases=6, allow_partial=True)
        b, _ = R.select_cases(iter(pool), max_cases=6, allow_partial=True)
        ka = [(x["category"], x["rec"]["chain_id"], x["step"]) for x in a]
        kb = [(x["category"], x["rec"]["chain_id"], x["step"]) for x in b]
        assert ka == kb
        assert a
        assert len({(x["rec"]["chain_id"], x["step"]) for x in a}) == len(a)
    check("选例确定且无重复步", determinism)

    selected, report = R.select_cases(iter(pool), max_cases=6, allow_partial=True)

    def chain_cap():
        counts = Counter(x["rec"]["chain_id"] for x in selected)
        assert counts and max(counts.values()) <= 2, counts
        assert len(counts) >= 2
    check("同链最多两例且有链间多样性", chain_cap)

    def category_contract():
        for x in selected:
            assert x["category"] in x["categories"]
            d = x["desc"]
            if x["category"] == "h_transfer":
                assert d["kind"] == "original" and d["n_h"] > 0
            elif x["category"] == "big_delta":
                assert d["kind"] == "original" and d["size"] >= 7
            elif x["category"] == "order_changes":
                assert d["kind"] == "original" and d["n_order"] >= 4
            elif x["category"] == "bridge":
                assert d["kind"] == "bridge"
            elif x["category"] == "ordinary":
                assert d["size"] <= 4 and not d["n_h"]
            elif x["category"] == "defect":
                assert d["n_defect"] > 0
    check("类别标签与实际观测一致", category_contract)

    def signature_order():
        a = C.Delta(bond_changes=[("m2", "m1", 2), ("m1", "m3", 1)])
        b = C.Delta(bond_changes=[("m3", "m1", 1), ("m1", "m2", 2)])
        assert R._bond_signature(a) == R._bond_signature(b)
    check("Δ 签名对动作顺序和键端点无序", signature_order)

    def shortages():
        try:
            R.select_cases([], quotas={"ordinary": 1}, allow_partial=False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("缺额未报错")
        x, rep = R.select_cases([], quotas={"ordinary": 1}, allow_partial=True)
        assert not x and rep["shortages"]["ordinary"] == 1
    check("分层缺额显式报告", shortages)

    def real_render():
        assert selected, "没有可渲染案例"
        with tempfile.TemporaryDirectory(dir=r"D:\dsh vm工作区\.tmp") as td:
            manifest, errors = R.render_batch(selected[:1], Path(td), size=(900, 600))
            assert not errors, errors
            assert len(manifest) == 1
            p = Path(td) / manifest[0]["image"]
            assert p.exists() and p.stat().st_size > 1000
            R.write_report(Path(td), manifest, report, [], DATA, "val")
            text = (Path(td) / "审查清单.md").read_text(encoding="utf-8")
            assert "#case-01" in text and '<a id="case-01">' in text
            assert manifest[0]["delta"]["bond_changes"] is not None
            assert manifest[0]["question"]
            json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
    check("真实图渲染、manifest与目录锚点", real_render)

    def no_visual_claim():
        # 自动检查只证明文件和元数据，不证明化学合理。
        with tempfile.TemporaryDirectory(dir=r"D:\dsh vm工作区\.tmp") as td:
            manifest, errors = R.render_batch(selected[:1], Path(td), size=(900, 600))
            assert not errors
            assert "不自动判断化学合理性" in R.__doc__
    check("工具不作自动化学合理性结论", no_visual_claim)

    print("\n" + "=" * 70)
    print(f"{sum(v for _, v, _ in checks)} 项通过，{sum(not v for _, v, _ in checks)} 项失败")
    print("=" * 70)
    for name, ok, msg in checks:
        if not ok:
            print(f"  [失败] {name}: {msg}")
    return 0 if all(v for _, v, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
