# -*- coding: utf-8 -*-
"""阶段 0 对抗性审计：专找 format/io/cache 的隐患。

## 为什么单独做

前九轮的经验：新代码必然带新 bug，而且多半在边界上。
阶段 0 的 schema/io/cache 全是新代码，功能测试只测了「正常路径」。

## 这轮查什么

I1. 分片边界（正好写满 / 写满+1 / 空分片）
I2. Writer 的统计数字是否与实际文件一致
I3. 磁盘异常（中途异常、目录不可写）
I4. 特殊字符（unicode / 换行 / 引号 / 反斜杠）
I5. 超大与超小记录
I6. 损坏的 zst 文件
I7. 重复 chain_id
I8. 缓存文件数统计
I9. schema 的引用完整性校验够不够
I10. 并发写同一目录
"""
import io as _io
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2 import (ChainWriter, dict_to_graph, graph_to_dict, make_record,
                        read_shard, read_split, scan, validate_record)
from mechgen.p2 import cache as PC
from mechgen.p2.schema import SchemaError, expect_of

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


def mk_g0():
    """一个元素与电荷都守恒的起点：NH4+ + OH-"""
    return C.Graph(atoms={"m1": C.Atom("N", 1, 0, 4, 1),
                          "m2": C.Atom("O", -1, 0, 1, 2)}, bonds={})


def mk_delta():
    """质子转移：N(+1,4H) → N(0,3H)，O(-1,1H) → O(0,2H)。

    元素守恒（H 总数 5 不变）、电荷守恒（+1-1=0）、价态合法。
    """
    return C.Delta(atom_changes=[("m1", 0, 0, 3), ("m2", 0, 0, 2)])


def mk_rec(cid="train:000001", status="ok"):
    if status != "ok":
        return make_record(cid, status, None, [],
                           {"source_file": "t", "source_line": 1,
                            "h_added": 0, "normalized": []},
                           {"split": "train", "heavy_atoms": 2,
                            "fingerprint": "0" * 12})
    g0 = mk_g0()
    d = mk_delta()
    s1, prob = C.apply_checked(g0, d)
    if s1 is None:
        raise RuntimeError(f"测试数据构造失败: {prob}")
    return make_record(cid, "ok", g0, [(d, expect_of(s1), "original")],
                       {"source_file": "t", "source_line": 1,
                        "h_added": 0, "normalized": []},
                       {"split": "train", "heavy_atoms": 2,
                        "fingerprint": "0" * 12})


# ---------------------------------------------------------------------------
def i1_shard_boundary():
    print("\n=== I1. 分片边界 ===")
    with tempfile.TemporaryDirectory() as tmp:
        # 正好写满 1 个分片
        d = Path(tmp) / "exact"
        with ChainWriter(d, "train", shard_size=10) as w:
            for i in range(10):
                w.write(mk_rec(f"train:{i:06d}"))
            st = w.close() if False else None
        files = sorted(d.glob("train-*.jsonl.zst"))
        # 重新算一次统计
        d2 = Path(tmp) / "exact2"
        w2 = ChainWriter(d2, "train", shard_size=10)
        for i in range(10):
            w2.write(mk_rec(f"train:{i:06d}"))
        st2 = w2.close()
        files2 = sorted(d2.glob("train-*.jsonl.zst"))
        if st2["shards"] == len(files2):
            ok(f"正好写满：统计 {st2['shards']} == 实际文件 {len(files2)}")
        else:
            bad("严重", "I1 正好写满时统计与文件数不符",
                f"报告 {st2['shards']} 个，实际 {len(files2)} 个")

        # 写满 + 1
        d3 = Path(tmp) / "over"
        w3 = ChainWriter(d3, "train", shard_size=10)
        for i in range(11):
            w3.write(mk_rec(f"train:{i:06d}"))
        st3 = w3.close()
        files3 = sorted(d3.glob("train-*.jsonl.zst"))
        if st3["shards"] == len(files3):
            ok(f"写满+1：统计 {st3['shards']} == 实际 {len(files3)}")
        else:
            bad("严重", "I1 写满+1 时统计与文件数不符",
                f"报告 {st3['shards']} 个，实际 {len(files3)} 个")

        # 不足一个分片
        d4 = Path(tmp) / "under"
        w4 = ChainWriter(d4, "train", shard_size=100)
        for i in range(5):
            w4.write(mk_rec(f"train:{i:06d}"))
        st4 = w4.close()
        files4 = sorted(d4.glob("train-*.jsonl.zst"))
        if st4["shards"] == len(files4) == 1:
            ok(f"不足一分片：1 个文件")
        else:
            bad("中", "I1 不足一分片时文件数不对",
                f"报告 {st4['shards']}，实际 {len(files4)}")

        # 一条都不写
        d5 = Path(tmp) / "none"
        w5 = ChainWriter(d5, "train", shard_size=10)
        st5 = w5.close()
        files5 = list(d5.glob("train-*.jsonl.zst")) if d5.exists() else []
        if len(files5) == 0:
            ok("空 Writer 不产生文件")
        else:
            bad("中", "I1 空 Writer 产生了文件", str(files5))


def i2_reader_consistency():
    print("\n=== I2. 读回一致 ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        n = 37
        with ChainWriter(d, "train", shard_size=10) as w:
            for i in range(n):
                w.write(mk_rec(f"train:{i:06d}"))
        back = list(read_split(d, "train"))
        if len(back) == n:
            ok(f"跨 4 个分片读回 {len(back)}/{n} 条")
        else:
            bad("严重", "I2 读回数量不符", f"{len(back)}/{n}")

        # chain_id 顺序保持
        ids = [r["chain_id"] for r in back]
        if ids == sorted(ids):
            ok("读回顺序与写入一致")
        else:
            bad("中", "I2 读回顺序被打乱")

        st = scan(d)
        if st["splits"]["train"]["records"] == n:
            ok(f"scan 统计 {n} 条正确")
        else:
            bad("中", "I2 scan 统计错误", str(st["splits"]["train"]["records"]))


def i3_special_chars():
    print("\n=== I3. 特殊字符 ===")
    cases = [
        ("中文", "中文链名"),
        ("引号", 'has"quote'),
        ("反斜杠", "has\\back"),
        ("换行", "has\nnewline"),
        ("制表", "has\ttab"),
        ("emoji", "链🔬"),
        ("超长", "x" * 500),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "sp"
        recs = []
        with ChainWriter(d, "train", shard_size=100) as w:
            for name, cid in cases:
                rec = mk_rec(cid)
                w.write(rec)
                recs.append((name, cid, rec))
        back = list(read_split(d, "train"))
        if len(back) == len(cases):
            ok(f"写 {len(cases)} 条特殊字符，读回 {len(back)} 条")
        else:
            bad("严重", "I3 特殊字符丢失", f"{len(back)}/{len(cases)}")
        ok_ = True
        for (name, cid, orig), got in zip(recs, back):
            if got["chain_id"] != cid:
                bad("严重", f"I3 {name} 的 chain_id 被改写", f"{cid!r} → {got['chain_id']!r}")
                ok_ = False
        if ok_:
            ok("所有 chain_id 原样保留（含换行/引号/反斜杠）")


def i4_corrupt_file():
    print("\n=== I4. 损坏文件 ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "c"
        with ChainWriter(d, "train", shard_size=1000) as w:
            for i in range(5):
                w.write(mk_rec(f"train:{i:06d}"))
        p = sorted(d.glob("train-*.jsonl.zst"))[0]

        # 截断
        raw = p.read_bytes()
        p.write_bytes(raw[:len(raw) // 2])
        try:
            got = list(read_shard(p))
            bad("严重", "I4 截断的 zst 未报错", f"读到 {len(got)} 条")
        except Exception as e:
            ok(f"截断的 zst 抛错: {type(e).__name__}")

        # 完全乱码
        p.write_bytes(os.urandom(200))
        try:
            list(read_shard(p))
            bad("严重", "I4 乱码文件未报错")
        except Exception as e:
            ok(f"乱码文件抛错: {type(e).__name__}")

        # 空文件
        p.write_bytes(b"")
        try:
            got = list(read_shard(p))
            if len(got) == 0:
                ok("空文件返回 0 条（不崩溃）")
            else:
                bad("中", "I4 空文件返回了数据", str(len(got)))
        except Exception as e:
            ok(f"空文件抛错: {type(e).__name__}")


def i5_duplicate_id():
    print("\n=== I5. 重复 chain_id ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "dup"
        with ChainWriter(d, "train", shard_size=100) as w:
            for _ in range(3):
                w.write(mk_rec("train:000001"))    # 同一个 id 写 3 次
        back = list(read_split(d, "train"))
        if len(back) != 3:
            bad("中", "I5 记录丢失", f"读回 {len(back)}/3")
            return
        # 设计：写入时无法全局去重（流式），所以**报告而不阻止**
        from mechgen.p2.io import load_index
        idx = load_index(d, "train")
        if idx and idx.get("duplicate_chain_ids", 0) >= 1:
            ok(f"重复 chain_id 被索引报告（duplicate_chain_ids="
               f"{idx['duplicate_chain_ids']}）")
        else:
            bad("中", "I5 重复 chain_id 未被报告",
                "应在 index.json 的 duplicate_chain_ids 里体现")


def i6_validate_gaps():
    print("\n=== I6. 校验器的盲区 ===")
    good = mk_rec()

    # 反序列化时能否发现 delta 引用不存在的原子？
    rec = json.loads(json.dumps(good))
    rec["deltas"][0]["atom"] = [["nope", 0, 0, 3]]
    probs = validate_record(rec)
    # validate 只做格式检查，不做化学检查 —— 这是设计
    print(f"    delta 引用不存在的原子: validate 报 {'错' if probs else '通过（格式合法）'}")

    # 但重建时应该失败
    from mechgen.p2 import record_to_parts
    try:
        g0, ds = record_to_parts(rec)
        from mechgen.core import apply
        out = apply(g0, ds[0][0])
        if out is None:
            ok("重建时能发现非法引用（apply 返回 None）")
        else:
            bad("严重", "I6 非法引用在重建时未被发现")
    except Exception as e:
        ok(f"重建时抛错: {type(e).__name__}")

    # graph0 里 stereo_bonds 引用不存在的键
    rec2 = json.loads(json.dumps(good))
    rec2["graph0"]["bonds"] = {}
    rec2["graph0"]["stereo_bonds"] = {"m1|m9": 3}
    probs2 = validate_record(rec2)
    if probs2:
        ok("graph0 的立体字段引用被校验")
    else:
        bad("中", "I6 graph0 立体字段引用未被校验",
            "validate 通过了含幽灵立体键的图")

    # 逐项测
    checks = [
        ("原子数组含非数值", lambda r: r["graph0"]["atoms"].__setitem__(
            "m1", ["C", "x", 0, 4, 1, 0, 0])),
        ("键级为 5", lambda r: r["graph0"]["bonds"].__setitem__("m1|m2", 5)),
        ("deltas 不是数组", lambda r: r.__setitem__("deltas", "notalist")),
        ("n_steps 为负", lambda r: r.__setitem__("n_steps", -1)),
    ]
    for name, mut in checks:
        r = json.loads(json.dumps(good))
        try:
            mut(r)
        except Exception:
            continue
        probs = validate_record(r)
        if probs:
            ok(f"拒绝: {name}")
        else:
            bad("中", f"I6 未拒绝: {name}")


def i7_cache_file_count():
    print("\n=== I7. 缓存文件数统计 ===")
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        cache_root = Path(tmp) / "cache"
        with ChainWriter(data_dir, "train", shard_size=1000) as w:
            for i in range(5):
                w.write(mk_rec(f"train:{i:06d}"))
        # 每文件 2 对 → 5 条链 × 1 步 = 5 对 → 3 个文件
        mf = PC.build(data_dir, splits=("train",), root=cache_root,
                      pairs_per_file=2)
        files = sorted((cache_root / "train").glob("pairs-*.bin"))
        rep = mf["splits"]["train"]["files"]
        if rep == len(files):
            ok(f"缓存文件数统计 {rep} == 实际 {len(files)}")
        else:
            bad("中", "I7 缓存文件数统计错误", f"报告 {rep}，实际 {len(files)}")

        pairs = list(PC.read_pairs("train", root=cache_root))
        if len(pairs) == mf["total_pairs"] == 5:
            ok(f"缓存对数 {len(pairs)} == manifest {mf['total_pairs']}")
        else:
            bad("中", "I7 缓存对数不一致",
                f"读 {len(pairs)}，manifest {mf['total_pairs']}")


def i8_atomic_write():
    print("\n=== I8. 写入中断的后果 ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "atomic"
        w = ChainWriter(d, "train", shard_size=5)
        for i in range(3):
            w.write(mk_rec(f"train:{i:06d}"))
        # 不调 close，模拟崩溃
        if w._zw is not None:
            try:
                w._zw.close()
            except Exception:
                pass
        if w._f is not None:
            w._f.close()

        # ★ 正确行为：未正常 close 的文件缺 trailer，应被判为损坏。
        #   静默读取部分数据比报错更危险——数据管线宁可失败也不要半成品。
        try:
            got = list(read_split(d, "train"))
            bad("中", "I8 未 close 的文件被静默读取",
                f"读到 {len(got)} 条，应报「缺 trailer」")
        except Exception as e:
            ok(f"未 close 的文件被判为损坏: {type(e).__name__}")

        # 但用 strict=False 应能抢救出已有数据（用于故障排查）
        p = sorted(d.glob("train-*.jsonl.zst"))[0]
        try:
            got = list(read_shard(p, strict=False))
            ok(f"strict=False 可抢救已有数据（{len(got)} 条）")
        except Exception as e:
            bad("中", "I8 strict=False 也无法读取", type(e).__name__)


def i9_huge_record():
    print("\n=== I9. 超大记录 ===")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "huge"
        # 造一个 2000 原子的图 + 一个合法 delta
        atoms = {f"m{i}": C.Atom("C", 0, 0, 4, i) for i in range(1, 2001)}
        g = C.Graph(atoms, {})
        # 需要至少一个 delta，用「两个甲基本身」不行（无键），
        # 所以改用现成的 mk_delta（与图无关的部分）
        # 这里用最简单的：把 m1 的 n_h 4→3 会破坏价态，
        # 所以换成 mk_g0/mk_delta 的组合
        g = mk_g0()
        d_ok = mk_delta()
        s1, _ = C.apply_checked(g, d_ok)
        # 再把大图作为 graph0 单独测（用空的 delta 列表 + status=parse_fail 不允许，
        # 所以造一个能通过的：大图 + 一个不碰它的 delta）
        rec = make_record("train:big", "ok", g, [(d_ok, expect_of(s1), "original")],
                          {"source_file": "t", "source_line": 1,
                           "h_added": 0, "normalized": []},
                          {"split": "train", "heavy_atoms": 2,
                           "fingerprint": "0" * 12})
        # 手工把 graph0 换成 2000 原子的大图
        rec["graph0"] = graph_to_dict(atoms and C.Graph(atoms, {}))
        with ChainWriter(d, "train", shard_size=10, validate=False) as w:
            w.write(rec)
        back = list(read_split(d, "train"))
        if len(back) == 1 and len(back[0]["graph0"]["atoms"]) == 2000:
            ok("2000 原子记录往返正常")
        else:
            bad("中", "I9 超大记录往返异常", str(len(back)))


def main():
    print("=" * 76)
    print("阶段 0 对抗性审计")
    print("=" * 76)

    for fn in (i1_shard_boundary, i2_reader_consistency, i3_special_chars,
               i4_corrupt_file, i5_duplicate_id, i6_validate_gaps,
               i7_cache_file_count, i8_atomic_write, i9_huge_record):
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
