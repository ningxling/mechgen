# -*- coding: utf-8 -*-
"""训练缓存自检：验证展开、一致性、过期检测。

运行：python mechgen/p2/selftest_cache.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2 import ChainWriter, make_record, read_split
from mechgen.p2 import cache as PC
from mechgen.p2.schema import dict_to_delta, dict_to_graph, expect_of

PASS = 0
FAIL = 0
ISSUES = []


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((n, d))
    print(f"  [FAIL] {n}  {d}")


def mk_graph(smiles_atoms, bonds):
    atoms = {}
    for k, (elem, chg, rad, nh, mp) in smiles_atoms.items():
        atoms[k] = C.Atom(elem, chg, rad, nh, mp)
    return C.Graph(atoms, bonds)


def build_toy_data(out_dir):
    """造 10 条链，每条 2 步，全部连续。

    用 NH4+ + OH-  ⇌  NH3 + H2O 的可逆质子转移，元素与电荷都守恒：
        g0:   m1 = N(+1) n_h=4      m2 = O(-1) n_h=1
        步1:  m1 → N(0) n_h=3       m2 → O(0) n_h=2       （正向）
        步2:  还原回 g0                                      （逆向）

    ★ 为什么不用「乙烷→乙烯」：那是脱氢，H 凭空消失会破坏元素守恒
      （apply_checked 正确拒绝）。质子转移才是守恒的合法变换。
    """
    out = Path(out_dir)
    with ChainWriter(out, "train", shard_size=5) as w:
        for i in range(10):
            g0 = mk_graph({"m1": ("N", 1, 0, 4, 1),
                           "m2": ("O", -1, 0, 1, 2)}, {})
            # 步1: 质子从 N 转移到 O，双方电荷中和
            d1 = C.Delta(atom_changes=[("m1", 0, 0, 3), ("m2", 0, 0, 2)])
            s1, prob1 = C.apply_checked(g0, d1)
            if s1 is None:
                raise RuntimeError(f"造数据失败（步1）: {prob1}")
            # 步2: 逆向
            d2 = C.Delta(atom_changes=[("m1", 1, 0, 4), ("m2", -1, 0, 1)])
            s2, prob2 = C.apply_checked(s1, d2)
            if s2 is None:
                raise RuntimeError(f"造数据失败（步2）: {prob2}")
            rec = make_record(
                chain_id=f"train:{i:06d}", status="ok", graph0=g0,
                deltas=[(d1, expect_of(s1), "original"),
                        (d2, expect_of(s2), "original")],
                provenance={"source_file": "toy", "source_line": i + 1,
                            "h_added": 0, "normalized": []},
                meta={"split": "train", "heavy_atoms": 2,
                      "fingerprint": f"{i:012d}"},
            )
            w.write(rec)


def main():
    print("=" * 70)
    print("训练缓存自检")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        cache_root = Path(tmp) / "cache"

        print("\n=== C1. 构建缓存 ===")
        build_toy_data(data_dir)
        n_chains = sum(1 for _ in read_split(data_dir, "train"))
        ok(f"造了 {n_chains} 条链主数据")

        mf = PC.build(data_dir, splits=("train",), root=cache_root)
        if mf["total_pairs"] == 20:
            ok(f"展开出 {mf['total_pairs']} 对（10 链 × 2 步）")
        else:
            bad("C1 展开对数不对", str(mf["total_pairs"]))
        if mf["total_replay_fail"] == 0:
            ok("重放零失败")
        else:
            bad("C1 有重放失败", str(mf["total_replay_fail"]))

        print("\n=== C2. 缓存内容正确 ===")
        pairs = list(PC.read_pairs("train", root=cache_root))
        if len(pairs) == 20:
            ok(f"读回 {len(pairs)} 对")
        else:
            bad("C2 读回数量不对", str(len(pairs)))

        # 逐对验证：state + delta 能重放出 expect
        n_ok = 0
        for p in pairs:
            g0 = dict_to_graph(p["state"])
            d = dict_to_delta(p["delta"])
            nxt, _ = C.apply_checked(g0, d, strict_valence=False)
            if nxt is not None and expect_of(nxt) == p["expect"]:
                n_ok += 1
        if n_ok == len(pairs):
            ok(f"全部 {n_ok} 对可重放且 expect 匹配")
        else:
            bad("C2 部分对无法重放", f"{n_ok}/{len(pairs)}")

        # 字段完整
        need = {"state", "delta", "expect", "kind", "chain_id", "step"}
        if all(need <= set(p) for p in pairs):
            ok("每对含全部 6 个字段")
        else:
            bad("C2 字段缺失", str(need - set(pairs[0])))

        print("\n=== C3. 一致性检查 ===")
        good, msg = PC.check(data_dir, root=cache_root)
        if good:
            ok("主数据未变时缓存校验通过")
        else:
            bad("C3 缓存误报过期", msg)

        # 改主数据 → 应检测到过期
        # （写一条 status=parse_fail 的记录：无 graph0/deltas 是合法的）
        with ChainWriter(data_dir, "train", shard_size=5) as w:
            rec = make_record("train:999999", "parse_fail", None, [],
                              {"source_file": "t", "source_line": 1,
                               "h_added": 0, "normalized": []},
                              {"split": "train", "heavy_atoms": 0,
                               "fingerprint": "9" * 12})
            w.write(rec)
        good2, msg2 = PC.check(data_dir, root=cache_root)
        if not good2:
            ok(f"主数据变动后缓存被判过期: {msg2}")
        else:
            bad("C3 主数据变了缓存仍通过")

        print("\n=== C4. 破损与空缓存 ===")
        empty = Path(tmp) / "empty"
        okx, msgx = PC.check(data_dir, root=empty)
        if not okx:
            ok(f"缓存不存在时报错: {msgx}")
        else:
            bad("C4 空缓存未报错")

        try:
            list(PC.read_pairs("train", root=empty))
            bad("C4 读不存在的缓存未抛错")
        except PC.CacheError:
            ok("读取不存在的缓存抛 CacheError")

        print("\n=== C5. 清理 ===")
        PC.clear(root=cache_root)
        if not cache_root.exists():
            ok("clear 删除缓存目录")
        else:
            bad("C5 clear 后目录仍在")

    print("\n" + "=" * 70)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    if ISSUES:
        for n, d in ISSUES:
            print(f"  · {n}  {d}")
    print("=" * 70)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
