# -*- coding: utf-8 -*-
"""特殊聚合块（PC/PM/RS/RC）处理的对抗性审计。

## 背景

FlowER 的链号 `|N` 不全是数字，还有 `PC`/`PM`/`RS`/`RC` 四个标记
（train 31,674 行、test 2,429 行）。这些不是机理链，而是多个不同反应
拼接的块，块内相邻行分子完全不同。

若不处理，会：
1. 产出 1–4 个毫无意义的步
2. 污染生成率统计（这正是之前「90.4%」错误数字的一部分来源）

## 这轮查什么

S1. 特殊块识别正确（各种非数字链号）
S2. 数字链号不被误判
S3. 空 chain_num 的向后兼容
S4. 状态优先级（special_block 不应被覆盖）
S5. validate_record 接受新状态
S6. 记录语义（special_block 应无 graph0/deltas）
S7. 修复脚本幂等
S8. 统计口径正确
"""
import io
import json
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2 import (ChainWriter, STATUSES, make_record, read_split,
                        validate_record)
from mechgen.p2.flower import (_open_flower_text, _STATUS_RANK, _worse,
                               parse_chain)
from mechgen.p2.schema import expect_of

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"

PASS = 0
FAIL = 0
ISSUES = []


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(sev, n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, n, d))
    print(f"  [{sev}] {n}  {d}")


# 守恒的测试变换
PT1 = "[NH4+:1].[OH-:2]>>[NH3:1].[OH2:2]"


def s1_detection():
    print("\n=== S1. 特殊块识别 ===")
    cases = ["PC", "PM", "RS", "RC", "pc", "X", "ABC123", "", "00123"]
    for num in cases:
        g0, ds, dg = parse_chain("t:1", [PT1], 1, chain_num=num)
        expect_special = bool(num) and not num.isdigit()
        is_special = dg.status == "special_block"
        if is_special == expect_special:
            ok(f"chain_num={num!r} → {dg.status}")
        else:
            bad("中", f"S1 {num!r} 判定错误",
                f"status={dg.status}, 期望{'special' if expect_special else '正常'}")

    # 特殊块必须零步、无 graph0
    g0, ds, dg = parse_chain("t:2", [PT1, PT1], 1, chain_num="PC")
    if g0 is None and ds == []:
        ok("特殊块不产出 graph0 与 Δ")
    else:
        bad("严重", "S1 特殊块仍产出数据", f"g0={g0 is not None}, steps={len(ds)}")


def s2_normal_not_misjudged():
    print("\n=== S2. 数字链号不误判 ===")
    for num in ["1", "12345", "0", "999999999"]:
        g0, ds, dg = parse_chain("t:1", [PT1], 1, chain_num=num)
        if dg.status != "special_block" and len(ds) == 1:
            ok(f"chain_num={num!r} 正常解析（{len(ds)} 步）")
        else:
            bad("严重", f"S2 {num!r} 被误判", f"status={dg.status}")


def s3_backward_compat():
    print("\n=== S3. 空 chain_num 向后兼容 ===")
    g0, ds, dg = parse_chain("t:1", [PT1], 1)          # 不传 chain_num
    if dg.status == "ok" and len(ds) == 1:
        ok("不传 chain_num 时正常解析（默认空字符串不判特殊）")
    else:
        bad("中", "S3 不传 chain_num 出错", dg.status)

    g0, ds, dg = parse_chain("t:1", [PT1], 1, chain_num="")
    if dg.status == "ok":
        ok("chain_num='' 正常解析")
    else:
        bad("中", "S3 空字符串被误判", dg.status)


def s4_priority():
    print("\n=== S4. 状态优先级 ===")
    if _STATUS_RANK.get("special_block", -1) > _STATUS_RANK.get("delta_fail", 99):
        ok("special_block 优先级高于 delta_fail")
    else:
        bad("中", "S4 special_block 优先级不是最高",
            f"{_STATUS_RANK.get('special_block')} vs {_STATUS_RANK.get('delta_fail')}")

    # _worse 应保留更严重者
    pairs = [
        ("special_block", "ok", "special_block"),
        ("special_block", "continuity_break", "special_block"),
        ("ok", "special_block", "special_block"),
    ]
    for a, b, expect in pairs:
        got = _worse(a, b)
        if got == expect:
            ok(f"_worse({a}, {b}) = {got}")
        else:
            bad("中", f"S4 _worse({a},{b}) 错误", f"{got} != {expect}")


def s5_validate_accepts():
    print("\n=== S5. validate_record 接受新状态 ===")
    if "special_block" in STATUSES:
        ok("STATUSES 含 special_block")
    else:
        bad("严重", "S5 STATUSES 缺 special_block")

    rec = make_record("t:x", "special_block", None, [],
                      {"source_file": "t", "source_line": 1,
                       "h_added": 0, "normalized": [],
                       "source_chain_num": "PC"},
                      {"split": "train", "heavy_atoms": 0,
                       "fingerprint": "0" * 12})
    probs = validate_record(rec)
    if not probs:
        ok("special_block 记录通过校验")
    else:
        bad("中", "S5 special_block 记录校验失败", str(probs))

    # special_block 不应要求 graph0/deltas
    rec2 = make_record("t:y", "special_block", None, [],
                       {"source_file": "t", "source_line": 1,
                        "h_added": 0, "normalized": []},
                       {"split": "train", "heavy_atoms": 0, "fingerprint": "0" * 12})
    if not validate_record(rec2):
        ok("special_block 不要求 graph0/deltas")
    else:
        bad("中", "S5 special_block 被要求 graph0", str(validate_record(rec2)))


def s6_record_semantics():
    print("\n=== S6. 记录语义 ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "sb"
        with ChainWriter(d, "train", shard_size=100) as w:
            # 一条特殊块 + 一条正常链
            g0 = C.Graph(atoms={"m1": C.Atom("N", 1, 0, 4, 1),
                                "m2": C.Atom("O", -1, 0, 1, 2)}, bonds={})
            dlt = C.Delta(atom_changes=[("m1", 0, 0, 3), ("m2", 0, 0, 2)])
            s1, _ = C.apply_checked(g0, dlt)
            w.write(make_record("train:000001", "special_block", None, [],
                                {"source_file": "t", "source_line": 1,
                                 "h_added": 0, "normalized": [],
                                 "source_chain_num": "PC"},
                                {"split": "train", "heavy_atoms": 0,
                                 "fingerprint": "0" * 12}))
            w.write(make_record("train:000002", "ok", g0,
                                [(dlt, expect_of(s1), "original")],
                                {"source_file": "t", "source_line": 2,
                                 "h_added": 0, "normalized": [],
                                 "source_chain_num": "12345"},
                                {"split": "train", "heavy_atoms": 2,
                                 "fingerprint": "0" * 12}))
        recs = list(read_split(d, "train"))
        if len(recs) == 2:
            sb = [r for r in recs if r["status"] == "special_block"]
            nm = [r for r in recs if r["status"] == "ok"]
            if sb and not sb[0].get("graph0") and not sb[0].get("deltas"):
                ok("special_block 记录无 graph0/deltas")
            else:
                bad("中", "S6 special_block 记录带了数据")
            if nm and nm[0].get("graph0"):
                ok("正常记录仍有 graph0")
            else:
                bad("严重", "S6 正常记录丢了 graph0")
        else:
            bad("中", "S6 记录数不对", str(len(recs)))


def s7_repair_idempotent():
    print("\n=== S7. 修复逻辑幂等 ===")
    # 模拟：把一条 status=ok 的记录改判为 special_block
    def repair(rec):
        cnum = (rec.get("provenance") or {}).get("source_chain_num", "")
        if cnum and not str(cnum).isdigit():
            rec["status"] = "special_block"
            rec["deltas"] = []
            rec.pop("graph0", None)
        return rec

    rec = make_record("t:1", "continuity_break", None, [],
                      {"source_file": "t", "source_line": 1,
                       "h_added": 0, "normalized": []},
                      {"split": "train", "heavy_atoms": 0, "fingerprint": "0" * 12})
    rec["provenance"]["source_chain_num"] = "PC"
    r1 = repair(json.loads(json.dumps(rec)))
    r2 = repair(json.loads(json.dumps(r1)))
    if r1 == r2:
        ok("修复两次结果一致（幂等）")
    else:
        bad("中", "S7 修复不幂等")

    # 正常记录不被改
    rec2 = make_record("t:2", "ok", None, [],
                       {"source_file": "t", "source_line": 1,
                        "h_added": 0, "normalized": [],
                        "source_chain_num": "12345"},
                       {"split": "train", "heavy_atoms": 0, "fingerprint": "0" * 12})
    # 注意这里 status=ok 但没 graph0，validate 会报错；
    # 这个测试只关心 repair 不改它
    r3 = repair(json.loads(json.dumps(rec2)))
    if r3["status"] == "ok":
        ok("正常链号不被改判")
    else:
        bad("严重", "S7 正常链被误改", r3["status"])


def s8_real_data():
    """S8: 真实数据上——遍历全量找出特殊块，验证零步。

    特殊块在文件末尾（RC/PC/PM/RS），抽样前面几万行抓不到。
    遍历 193 万行只做纯 IO（约 8 秒），只对特殊块调 parse_chain。
    """
    print("\n=== S8. 真实数据（全量遍历，只解析特殊块）===")
    from mechgen.p2.flower import iter_raw_chains

    found = []
    for cid, cnum, lines, fl in iter_raw_chains(FLOWER, "train"):
        if not str(cnum).isdigit():
            g0, ds, dg = parse_chain(cid, lines, fl, chain_num=cnum)
            found.append((cnum, len(lines), dg.status, len(ds),
                          g0 is None))

    print(f"    找到 {len(found)} 个特殊块")
    names = sorted({f[0] for f in found})
    print(f"    链号: {names}")
    total_lines = sum(f[1] for f in found)
    total_steps = sum(f[3] for f in found)
    print(f"    原始行数 {total_lines:,} → 产出 {total_steps} 步")

    if set(names) == {"RC", "PC", "PM", "RS"}:
        ok(f"识别出全部 4 类特殊链号")
    else:
        bad("中", "S8 特殊链号集合不符", str(names))

    if all(f[2] == "special_block" for f in found):
        ok("全部判为 special_block")
    else:
        bad("严重", "S8 有特殊块未被判为 special_block",
            str([f for f in found if f[2] != "special_block"]))

    if total_steps == 0:
        ok(f"特殊块零产出（{total_lines:,} 行 → 0 步）")
    else:
        bad("严重", "S8 特殊块仍产出步", str(total_steps))

    if all(f[4] for f in found):
        ok("特殊块无 graph0")
    else:
        bad("严重", "S8 特殊块带了 graph0")


def main():
    print("=" * 76)
    print("特殊聚合块处理：对抗性审计")
    print("=" * 76)

    for fn in (s1_detection, s2_normal_not_misjudged, s3_backward_compat,
               s4_priority, s5_validate_accepts, s6_record_semantics,
               s7_repair_idempotent, s8_real_data):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 76)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 76)
    for sev, n, d in ISSUES:
        print(f"  [{sev}] {n}  {d}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
