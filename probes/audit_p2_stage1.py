# -*- coding: utf-8 -*-
"""阶段 1 对抗性审计：FlowER 解析的边界与统计正确性。

## 按纪律：功能测试过了不等于可以交付

小样本（8000 行）跑通了，但只验证了「正常路径」。

## 这轮查什么

F1. 链边界（首链 / 末链 / 链号跳变 / 链号乱序）
F2. 单步链 / 全空步链 / 全解析失败链
F3. 部分行解析失败时状态是否正确
F4. 记录能否重放（graph0 + Δ 序列）
F5. 统计数字是否与实际一致
F6. max_lines 截断的影响
F7. 内存占用（data.zip 是 stored，目前全读入内存）
F8. 链号冲突（不同 split 同号）
F9. 空文件 / 不存在路径 / 损坏 zip
F10. 状态优先级（parse_fail vs continuity_break）
"""
import io
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import (ChainDiag, _break_kind, heavy_count,
                               iter_raw_chains, parse_chain, to_record)
from mechgen.p2.io import ChainWriter, read_split
from mechgen.p2.schema import record_to_parts, validate_record
from mechgen.p2.build_flower import build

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


# ---------------------------------------------------------------------------
# 守恒的测试变换（FlowER 实测每个有效步 100% 元素与电荷守恒）
# 所以测试数据也必须守恒，否则会被 apply_checked 拒绝（那是正确行为）
PT1 = "[NH4+:1].[OH-:2]>>[NH3:1].[OH2:2]"          # 质子转移
PT2 = "[CH2:1]=[O:2]>>[CH2+:1][O-:2]"               # 电荷分离
PT3 = "[CH:1]#[N:2]>>[CH+:1]=[N-:2]"                # 三键降双键 + 电荷分离


def f1_chain_boundaries():
    print("\n=== F1. 链边界 ===")
    # 造一个假 zip：链号跳变、乱序、单行链
    lines = [
        f"{PT1}|1",
        f"{PT2}|1",
        f"{PT3}|2",              # 链号跳变（没有 3）
        "CCO>>CCO|5",            # 空步
    ]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        inner_buf = io.BytesIO()
        with zipfile.ZipFile(inner_buf, "w") as iz:
            from mechgen.p2.flower import DATASET_DEFAULT, split_files as _sf
            iz.writestr(_sf(DATASET_DEFAULT)["train"],
                        "\n".join(lines) + "\n")
        datazip = Path(tmp) / "data.zip"
        datazip.write_bytes(inner_buf.getvalue())

        outer = Path(tmp) / "f.zip"
        with zipfile.ZipFile(outer, "w") as oz:
            oz.write(datazip, "data.zip")

        got = list(iter_raw_chains(outer, "train"))
        if len(got) == 3:
            ok(f"3 条链（链号 1/2/5），实际 {len(got)}")
        else:
            bad("严重", "F1 链数不对", f"{len(got)}，期望 3")

        ids = [x[0] for x in got]
        exp_ids = [f"{DATASET_DEFAULT}:train:{i:06d}" for i in (1, 2, 3)]
        if ids == exp_ids:
            ok(f"chain_id 正确: {ids}")
        else:
            bad("严重", "F1 chain_id 错误", str(ids))

        # 元组是 (chain_id, chain_num, lines, first_line)
        line0 = got[0][3]
        line1 = got[1][3]
        if line0 == 1 and line1 == 3:
            ok("source_line 正确（首链 1，第二链 3）")
        else:
            bad("中", "F1 source_line 不对", f"{line0}, {line1}")

        # 原始链号应保留
        nums = [x[1] for x in got]
        if nums == ["1", "2", "5"]:
            ok(f"原始链号保留: {nums}")
        else:
            bad("中", "F1 原始链号丢失", str(nums))

        # 第一条链应有 2 行
        if len(got[0][2]) == 2:
            ok("首链包含 2 行")
        else:
            bad("中", "F1 首链行数不对", str(len(got[0][2])))

        # 末链（只有 1 行空步）
        if len(got[-1][2]) == 1:
            ok("末链包含 1 行（空步）")
        else:
            bad("中", "F1 末链行数不对", str(len(got[-1][2])))


def f2_degenerate_chains():
    print("\n=== F2. 退化链 ===")
    # 单步链
    g0, ds, dg = parse_chain("t:1", [PT1], 1)
    if g0 is not None and len(ds) == 1 and dg.status == "ok":
        ok(f"单步链解析成功（1 步，status=ok）")
    else:
        bad("中", "F2 单步链失败", f"status={dg.status}")

    # 全空步
    g0, ds, dg = parse_chain("t:2", ["CO>>CO"], 1)
    if g0 is None and ds == [] and dg.status == "empty":
        ok("全空步链 → status=empty，无 graph0")
    else:
        bad("中", "F2 全空步链处理错误", f"status={dg.status}")

    # 全解析失败
    g0, ds, dg = parse_chain("t:3", ["XX>>YY"], 1)
    if g0 is None and dg.status == "empty":
        ok(f"全解析失败链 → status={dg.status}（解析失败 {dg.n_parse_fail}）")
    else:
        bad("中", "F2 全解析失败链处理错误", f"status={dg.status}")

    # 空行列表
    g0, ds, dg = parse_chain("t:4", [], 1)
    if g0 is None and dg.status == "empty":
        ok("空行列表 → status=empty")
    else:
        bad("中", "F2 空行列表处理错误")


def f3_partial_parse_fail():
    print("\n=== F3. 部分行解析失败 ===")
    lines = [PT1, "BADSMILES>>XX", PT1.replace(">>", ">>")]
    g0, ds, dg = parse_chain("t:5", lines, 1)
    if dg.status == "parse_fail":
        ok(f"部分失败 → status=parse_fail（失败 {dg.n_parse_fail} 行）")
    else:
        bad("中", "F3 状态未标 parse_fail", dg.status)
    if g0 is not None and len(ds) >= 1:
        ok(f"仍产出可用部分（{len(ds)} 步）—— 记录保留而非整体丢弃")
    else:
        bad("中", "F3 部分失败时未保留可用数据")

    # 状态优先级：parse_fail 应优先于 continuity_break
    PT1_REV = "[NH3:1].[OH2:2]>>[NH4+:1].[OH-:2]"
    lines2 = [PT1, "BAD>>XX", PT1_REV]
    g0, ds, dg = parse_chain("t:6", lines2, 1)
    if dg.status == "parse_fail":
        ok("parse_fail 优先于 continuity_break")
    else:
        bad("中", "F3 状态优先级错误", dg.status)


def f4_replayable():
    print("\n=== F4. 记录可重放 ===")
    pt_rev = "[NH3:1].[OH2:2]>>[NH4+:1].[OH-:2]"   # PT1 的逆向
    # 「断裂」用例必须保持 map 号元素一致，否则会触发 map_conflict
    pt_other = "[NH4+:1].[OH-:2]>>[NH2-:1].[OH3+:2]"
    cases = [
        ("连续多步", [PT1, pt_rev]),                 # P1 == R2
        ("断裂", [PT1, pt_other]),                   # P1 ≠ R2（map 号一致）
        ("含空步", [PT1, "CCO>>CCO", pt_rev]),
    ]
    for name, lines in cases:
        g0, ds, dg = parse_chain("t:x", lines, 1)
        if g0 is None:
            bad("中", f"F4 {name} 解析失败", dg.status)
            continue
        rec = to_record("t:x", g0, ds, dg, "train")
        probs = validate_record(rec)
        if probs:
            bad("严重", f"F4 {name} 记录校验失败", str(probs))
            continue
        gg, dds = record_to_parts(rec)
        cur = gg
        failed = False
        for (d, exp) in dds:
            nxt, probs2 = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                failed = True
                break
            cur = nxt
        if not failed:
            ok(f"F4 {name} 可重放（{len(dds)} 步）")
        else:
            bad("严重", f"F4 {name} 重放失败")


def f5_stats_accuracy():
    print("\n=== F5. 统计准确性 ===")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "st"
        st = build(split="train", flower_zip=FLOWER, out_dir=out,
                   max_lines=3000, verbose=False)
        # 实际写盘条数
        n_written = sum(1 for _ in read_split(out, "train"))
        if n_written == st["chains"]:
            ok(f"写盘 {n_written} 条 == 统计 chains {st['chains']}")
        else:
            bad("严重", "F5 写盘条数与统计不符",
                f"{n_written} vs {st['chains']}")

        # status 求和
        s = sum(st["status"].values())
        if s == st["chains"]:
            ok(f"status 求和 {s} == chains")
        else:
            bad("中", "F5 status 求和不符", f"{s} vs {st['chains']}")

        # 步数：所有 ok/continuity_break 链的步数之和
        total_steps = sum(len(r.get("deltas") or [])
                          for r in read_split(out, "train"))
        if total_steps == st["steps"]:
            ok(f"步数 {total_steps} == 统计 steps")
        else:
            bad("严重", "F5 步数与统计不符",
                f"{total_steps} vs {st['steps']}")


def f6_max_lines():
    print("\n=== F6. max_lines 截断 ===")
    with tempfile.TemporaryDirectory() as tmp:
        a = build(split="train", flower_zip=FLOWER,
                  out_dir=Path(tmp) / "a", max_lines=200, verbose=False)
        b = build(split="train", flower_zip=FLOWER,
                  out_dir=Path(tmp) / "b", max_lines=2000, verbose=False)
        if a["chains"] < b["chains"]:
            ok(f"max_lines 生效（200 行 {a['chains']} 链 < 2000 行 {b['chains']} 链）")
        else:
            bad("中", "F6 max_lines 没生效")

        # 截断不应产生非法记录
        for rec in read_split(Path(tmp) / "a", "train"):
            probs = validate_record(rec)
            if probs:
                bad("严重", "F6 截断产生非法记录", str(probs[:2]))
                break
        else:
            ok("截断处的记录仍合法")


def f7_memory():
    print("\n=== F7. 内存占用 ===")
    import tracemalloc
    import gc

    # 实测：遍历前 3000 行时的内存峰值
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    n = 0
    for chain_id, _cn, lines, fl in iter_raw_chains(FLOWER, "train", max_lines=3000):
        n += 1
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    mb = (peak - base) / 1e6
    print(f"    遍历 3000 行（{n} 链）的内存增量峰值: {mb:.1f} MB")
    if mb > 150:
        bad("中", "F7 内存占用过高", f"{mb:.0f} MB，疑似把 data.zip 整体读入")
    else:
        ok(f"流式读取，内存增量仅 {mb:.0f} MB（未整体载入 238 MB）")


def f8_split_collision():
    print("\n=== F8. 跨 split 链号冲突 ===")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "split"
        for sp in ("train", "test"):
            build(split=sp, flower_zip=FLOWER, out_dir=out,
                  max_lines=2000, verbose=False)
        ids = set()
        coll = 0
        for sp in ("train", "test"):
            for rec in read_split(out, sp):
                cid = rec["chain_id"]
                if cid in ids:
                    coll += 1
                ids.add(cid)
        if coll == 0:
            ok(f"train/test 的 chain_id 无冲突（共 {len(ids)} 个）")
        else:
            bad("严重", "F8 chain_id 跨 split 冲突", f"{coll} 个")


def f9_bad_inputs():
    print("\n=== F9. 异常输入 ===")
    # 不存在的 zip
    try:
        list(iter_raw_chains(r"D:\nope\nope.zip", "train"))
        bad("中", "F9 不存在的 zip 未报错")
    except Exception as e:
        ok(f"不存在的 zip 抛错: {type(e).__name__}")

    # 未知 split
    try:
        list(iter_raw_chains(FLOWER, "weird"))
        bad("中", "F9 未知 split 未报错")
    except Exception as e:
        ok(f"未知 split 抛错: {type(e).__name__}")

    # 损坏的 zip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "bad.zip"
        p.write_bytes(b"not a zip at all")
        try:
            list(iter_raw_chains(p, "train"))
            bad("中", "F9 损坏 zip 未报错")
        except Exception as e:
            ok(f"损坏 zip 抛错: {type(e).__name__}")

    # zip 里没有 data.zip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "empty.zip"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("other.txt", "hi")
        try:
            list(iter_raw_chains(p, "train"))
            bad("中", "F9 缺 data.zip 未报错")
        except Exception as e:
            ok(f"缺 data.zip 抛错: {type(e).__name__}")


def f10_record_semantics():
    print("\n=== F10. 记录语义 ===")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "sem"
        build(split="train", flower_zip=FLOWER, out_dir=out,
              max_lines=5000, verbose=False)
        n_ok = n_break = n_empty = 0
        for rec in read_split(out, "train"):
            st = rec["status"]
            if st == "ok":
                n_ok += 1
                if not rec.get("graph0") or not rec.get("deltas"):
                    bad("严重", "F10 status=ok 但缺 graph0/deltas",
                        rec["chain_id"])
                    break
            elif st == "continuity_break":
                n_break += 1
                if not rec.get("graph0"):
                    bad("严重", "F10 continuity_break 但缺 graph0", rec["chain_id"])
                    break
            elif st == "empty":
                n_empty += 1
                if rec.get("graph0"):
                    bad("中", "F10 status=empty 却有 graph0", rec["chain_id"])
                    break
        ok(f"状态语义一致（ok {n_ok} / break {n_break} / empty {n_empty}）")

        # diag 字段存在且可用
        for rec in read_split(out, "train"):
            diag = (rec.get("meta") or {}).get("diag")
            if not diag or "n_break" not in diag:
                bad("中", "F10 缺 diag 诊断信息", rec["chain_id"])
                break
        else:
            ok("每条记录都带 diag 诊断")



def f11_break_kind_robustness():
    """F11: _break_kind 必须容忍两侧原子集合不同。

    ★ 这是真实崩溃过的场景（2026-11-30 阶段 1，240,000 链处）：
      断裂时下一步的反应物可能有当前状态没有的原子，
      直接 a.atoms[i] 会 KeyError，导致跑了 59 分钟的任务崩掉。
    """
    print("\n=== F11. _break_kind 的健壮性 ===")
    from mechgen.p2.flower import _break_kind

    a = C.Graph(atoms={"m1": C.Atom("N", 1, 0, 4, 1),
                       "m2": C.Atom("O", -1, 0, 1, 2)}, bonds={})
    # b 有一个 a 里没有的原子 m14
    b = C.Graph(atoms={"m1": C.Atom("N", 1, 0, 4, 1),
                       "m14": C.Atom("C", 0, 0, 4, 14)},
                bonds={("m1", "m14"): 1})
    try:
        k = _break_kind(a, b)
        ok(f"原子集合不同时不崩溃，分类为 {k}")
    except KeyError as e:
        bad("严重", "F11 原子集合不同导致 KeyError", str(e))
    except Exception as e:
        bad("中", "F11 其他异常", f"{type(e).__name__}: {e}")

    # 各类断裂分类正确
    # 纯 H 转移需要**显式 H 原子**：H 从一个原子的键移到另一个
    a_h = C.Graph(
        atoms={"m1": C.Atom("N", 0, 0, 3, 1),
               "m2": C.Atom("H", 0, 0, 0, 2),
               "m3": C.Atom("O", 0, 0, 1, 3)},
        bonds={("m1", "m2"): 1, ("m3", "m2"): 0} if False else {("m1", "m2"): 1},
    )
    target_h = C.Graph(
        atoms={"m1": C.Atom("N", 0, 0, 3, 1),
               "m2": C.Atom("H", 0, 0, 0, 2),
               "m3": C.Atom("O", 0, 0, 1, 3)},
        bonds={("m3", "m2"): 1},
    )
    cases = [
        ("纯 H 转移", a_h, target_h, "h_shift"),
        ("原子集合不同", a, b, "different_atoms"),
    ]
    for name, src, target, expect in cases:
        try:
            k = _break_kind(src, target)
            if k == expect:
                ok(f"{name} → {k}")
            else:
                bad("中", f"F11 {name} 分类不符", f"{k} != {expect}")
        except Exception as e:
            bad("严重", f"F11 {name} 崩溃", str(e))

    # 自反：同一个图不应崩溃
    try:
        _break_kind(a, a)
        ok("同一图（无变化）不崩溃")
    except Exception as e:
        bad("中", "F11 自反场景崩溃", str(e))


def main():
    print("=" * 76)
    print("阶段 1 对抗性审计")
    print("=" * 76)

    for fn in (f1_chain_boundaries, f2_degenerate_chains, f3_partial_parse_fail,
               f4_replayable, f5_stats_accuracy, f6_max_lines, f7_memory,
               f8_split_collision, f9_bad_inputs, f10_record_semantics,
               f11_break_kind_robustness):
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
