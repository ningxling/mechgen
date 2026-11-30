# -*- coding: utf-8 -*-
"""阶段 0 验收：格式往返测试。

## 测什么

1. **原子级往返**：Atom → list → Atom 完全一致
2. **图级往返**：Graph → dict → Graph 后 signature 相同、所有字段一致
3. **Δ 级往返**：Delta → dict → Delta 后所有 8 个字段一致
4. **记录级往返**：写盘 → 读回，重放后每个状态的 signature 与原始一致
5. **重放校验**：apply_checked 后与 expect 位匹配
6. **分片**：跨分片边界不丢数据
7. **坏数据**：非法记录必须被 validate 拒绝

## 数据

真实的 FlowER 链（1000 条），不是构造的样例。
"""
import io
import json
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2 import (ChainWriter, DELTA_KINDS, FORMAT_VERSION, SchemaError,
                        dict_to_delta, dict_to_graph, delta_to_dict,
                        dict_to_graph as d2g, expect_of, graph_to_dict,
                        list_to_atom, atom_to_list, make_record, read_split,
                        record_to_parts, scan, validate_record)

PS = Chem.SmilesParserParams()
PS.removeHs = False

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
DATA_DIR = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower_test"

PASS = 0
FAIL = 0
ISSUES = []

GRAPH_FIELDS = ("atoms", "bonds", "stereo_bonds", "stereo_atoms", "bond_dirs")
DELTA_FIELDS = ("atom_changes", "bond_changes", "added_atoms", "removed_atoms",
                "chiral_changes", "isotope_changes", "stereo_changes",
                "dir_changes")


def ok(name, detail=""):
    global PASS
    PASS += 1
    print(f"  [OK] {name}")
    if detail:
        print(f"        {detail}")


def bad(name, detail=""):
    global FAIL
    FAIL += 1
    ISSUES.append((name, detail))
    print(f"  [FAIL] {name}  {detail}")


def g(smi):
    m = Chem.MolFromSmiles(smi, PS)
    return C.from_rdkit(m) if m is not None else None


# ---------------------------------------------------------------------------
def load_flower_chains(n_chains=1000, max_lines=40000):
    """从 FlowER 加载 n_chains 条真实链，转成 [(graph0, [(delta, expect)])]。"""
    outer = zipfile.ZipFile(FLOWER)
    inner = zipfile.ZipFile(io.BytesIO(outer.read("data.zip")))
    outer.close()

    groups = defaultdict(list)
    with inner.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    inner.close()

    out = []
    n_cont = 0
    n_skip = 0
    for num, steps in groups.items():
        if len(out) >= n_chains:
            break
        pairs = []
        for line in steps:
            if ">>" not in line:
                continue
            r, p = line.split(">>", 1)
            rg, pg = g(r), g(p)
            if rg is None or pg is None:
                continue
            if rg.signature() == pg.signature():
                continue          # 空步
            pairs.append((rg, pg))
        if not pairs:
            continue

        # ★ 阶段 0 只测「格式」，所以只取**严格连续**的链。
        #
        #   原因：记录里的 Δ 必须从 graph0 顺序推出。若链不连续
        #   （pairs[i][1] != pairs[i+1][0]），把 Δ_i = diff(pairs[i][0], pairs[i][1])
        #   串起来就会让 Δ_{i+1} 作用在错误的状态上。
        #
        #   这不是格式缺陷，而是 Phase 2/3 要解决的「链不连续」问题
        #   （需用桥接步填 gap）。阶段 0 不该被它干扰。
        continuous = all(
            pairs[i][1].signature() == pairs[i + 1][0].signature()
            for i in range(len(pairs) - 1)
        )
        if not continuous:
            n_skip += 1
            continue
        n_cont += 1

        g0 = pairs[0][0]
        deltas = []
        cur = g0
        for (rg, pg) in pairs:
            if rg.signature() != cur.signature():
                break
            d = C.diff(cur, pg)
            deltas.append((d, expect_of(pg), "original"))
            cur = pg
        if deltas:
            out.append((f"train:{str(num).zfill(6)}", g0, deltas))

    print(f"  （连续链 {n_cont} 条采用，非连续 {n_skip} 条跳过）")
    return out


# ---------------------------------------------------------------------------
def t_atom_roundtrip():
    print("\n=== T1. 原子级往返 ===")
    cases = [
        C.Atom("C", 0, 0, 3, 1),
        C.Atom("O", -1, 0, 0, 2),
        C.Atom("C", 0, 1, 2, 0),          # 自由基
        C.Atom("C", 0, 0, 3, 7, 13, 2),   # 同位素 + 手性
        C.Atom("H", 0, 0, 0, 99),
    ]
    for a in cases:
        back = list_to_atom(atom_to_list(a))
        if back == a:
            ok(f"原子往返 {a.elem} charge={a.charge} iso={a.isotope} chiral={a.chiral}")
        else:
            bad("T1 原子往返失败", f"{a} → {back}")

    # 非法：长度不对
    for badv in ([], [1, 2], ["C", 0, 0, 3, 1, 0, 0, 9]):
        try:
            list_to_atom(badv)
            bad("T1 非法原子数组未被拒", str(badv))
        except SchemaError:
            pass
    ok("非法原子数组被拒")


def t_graph_roundtrip(chains):
    print("\n=== T2. 图级往返（真实数据）===")

    def cmp(g1, g2):
        diffs = []
        if set(g1.atoms) != set(g2.atoms):
            diffs.append("atoms 键集")
        else:
            for k in g1.atoms:
                if g1.atoms[k] != g2.atoms[k]:
                    diffs.append(f"atom {k}")
                    break
        if g1.bonds != g2.bonds:
            diffs.append("bonds")
        if g1.stereo_bonds != g2.stereo_bonds:
            diffs.append("stereo_bonds")
        if g1.stereo_atoms != g2.stereo_atoms:
            diffs.append("stereo_atoms")
        if g1.bond_dirs != g2.bond_dirs:
            diffs.append("bond_dirs")
        return diffs

    n = 0
    fails = 0
    for chain_id, g0, deltas in chains[:300]:
        back = dict_to_graph(graph_to_dict(g0))
        d = cmp(g0, back)
        n += 1
        if d or g0.signature() != back.signature():
            fails += 1
            if fails <= 3:
                bad("T2 图往返不一致", f"{chain_id}: {d}")
    if fails == 0:
        ok(f"{n} 个真实图往返完全一致（5 个字段 + signature）")
    else:
        bad(f"T2 有 {fails}/{n} 个图往返不一致")

    # 带立体信息的构造用例
    for smi in ["C/C=C/C", "[C@H](F)(Cl)Br", "[13CH4]"]:
        gg = g(smi)
        if gg is None:
            continue
        back = dict_to_graph(graph_to_dict(gg))
        if cmp(gg, back) == [] and gg.signature() == back.signature():
            ok(f"立体/同位素图往返 {smi}")
        else:
            bad(f"T2 立体图往返失败 {smi}", str(cmp(gg, back)))


def t_delta_roundtrip(chains):
    print("\n=== T3. Δ 级往返（真实数据）===")
    n = 0
    fails = 0
    for chain_id, g0, deltas in chains[:300]:
        for i, (d, exp, kind) in enumerate(deltas):
            payload = delta_to_dict(d, expect=exp, kind=kind)
            back = dict_to_delta(payload)
            n += 1
            diff = [f for f in DELTA_FIELDS if getattr(d, f) != getattr(back, f)]
            if diff:
                fails += 1
                if fails <= 3:
                    bad("T3 Δ 往返不一致", f"{chain_id} 第{i}步: {diff}")
    if fails == 0:
        ok(f"{n} 个真实 Δ 往返完全一致（8 个字段）")
    else:
        bad(f"T3 有 {fails}/{n} 个 Δ 往返不一致")

    # 覆盖所有字段的构造用例
    full = C.Delta(
        atom_changes=[("m1", 0, 0, 2)],
        bond_changes=[("m1", "m2", 2)],
        added_atoms={"m9": C.Atom("C", 0, 0, 4, 9)},
        removed_atoms=["m8"],
        chiral_changes=[("m1", 2)],
        isotope_changes=[("m1", 13)],
        stereo_changes=[("m1", "m2", 3)],
        dir_changes=[("m1", "m2", 4)],
    )
    back = dict_to_delta(delta_to_dict(full))
    diff = [f for f in DELTA_FIELDS if getattr(full, f) != getattr(back, f)]
    if not diff:
        ok("全字段 Δ 往返一致（8/8）")
    else:
        bad("T3 全字段 Δ 往返失败", str(diff))


def t_record_roundtrip(chains, tmpdir):
    print("\n=== T4. 记录级往返（写盘 → 读回 → 重放）===")
    out_dir = Path(tmpdir) / "rec"
    written = 0
    with ChainWriter(out_dir, "train", shard_size=100) as w:
        for chain_id, g0, deltas in chains[:200]:
            rec = make_record(
                chain_id=chain_id, status="ok", graph0=g0, deltas=deltas,
                provenance={"source_file": "train.txt", "source_line": 1,
                            "h_added": 0, "normalized": []},
                meta={"split": "train", "heavy_atoms": 0, "fingerprint": "000000"},
            )
            w.write(rec)
            written += 1

    read_back = 0
    replay_fail = 0
    sig_mismatch = 0
    for rec in read_split(out_dir, "train"):
        read_back += 1
        g0, ds = record_to_parts(rec)
        if g0 is None:
            replay_fail += 1
            continue
        cur = g0
        for (d, exp) in ds:
            nxt, problems = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                replay_fail += 1
                break
            if exp and expect_of(nxt) != exp:
                sig_mismatch += 1
                break
            cur = nxt

    if read_back == written:
        ok(f"写入 {written} 条，读回 {read_back} 条（数量一致）")
    else:
        bad("T4 数量不一致", f"写 {written} 读 {read_back}")
    if replay_fail == 0:
        ok("全部记录重放成功（apply_checked 无失败）")
    else:
        bad("T4 有重放失败", f"{replay_fail} 条")
    if sig_mismatch == 0:
        ok("全部 Δ 的 expect 校验位匹配")
    else:
        bad("T4 expect 校验不匹配", f"{sig_mismatch} 条")


def t_sharding(chains, tmpdir):
    print("\n=== T5. 分片边界 ===")
    out_dir = Path(tmpdir) / "shard"
    n = 250
    with ChainWriter(out_dir, "train", shard_size=100) as w:
        for chain_id, g0, deltas in chains[:n]:
            rec = make_record(chain_id, "ok", g0, deltas[:1],
                              {"source_file": "t", "source_line": 1,
                               "h_added": 0, "normalized": []},
                              {"split": "train", "heavy_atoms": 0,
                               "fingerprint": "0" * 12})
            w.write(rec)

    files = sorted(out_dir.glob("train-*.jsonl.zst"))
    if len(files) == 3:      # 100 + 100 + 50
        ok(f"{n} 条按 100 分片 → {len(files)} 个文件")
    else:
        bad("T5 分片数不对", f"期望 3，得到 {len(files)}")

    total = sum(1 for _ in read_split(out_dir, "train"))
    if total == n:
        ok(f"跨分片读取不丢数据（{total}/{n}）")
    else:
        bad("T5 跨分片读取丢数据", f"{total}/{n}")

    st = scan(out_dir)
    if st["total"] == n:
        ok(f"scan 统计正确: {st['splits']['train']['records']} 条")
    else:
        bad("T5 scan 统计错误", str(st["total"]))


def t_validate():
    print("\n=== T6. 校验器能发现坏数据 ===")
    good = {
        "v": FORMAT_VERSION, "chain_id": "train:000001", "status": "ok",
        "n_steps": 1,
        "graph0": {"atoms": {"m1": ["C", 0, 0, 3, 1, 0, 0]}, "bonds": {}},
        "deltas": [{"atom": [["m1", 0, 0, 2]], "expect": "a1b2c3d4",
                    "kind": "original"}],
        # ★ provenance.source_file 与 meta.split 是必填（2026-11-30 审计）
        "provenance": {"source_file": "train.txt", "source_line": 1},
        "meta": {"split": "train"},
    }
    if not validate_record(good):
        ok("合法记录通过校验")
    else:
        bad("T6 合法记录被误拒", str(validate_record(good)))

    bads = [
        ("版本错", {**good, "v": 99}),
        ("chain_id 空", {**good, "chain_id": ""}),
        ("status 非法", {**good, "status": "weird"}),
        ("n_steps 不符", {**good, "n_steps": 5}),
        ("ok 但无 graph0", {**good, "graph0": None}),
        ("ok 但无 deltas", {**good, "deltas": []}),
        ("原子数组长度错", {**good, "graph0": {
            "atoms": {"m1": ["C", 0, 0]}, "bonds": {}}}),
        ("悬空键", {**good, "graph0": {
            "atoms": {"m1": ["C", 0, 0, 3, 1, 0, 0]},
            "bonds": {"m1|m9": 1}}}),
        ("expect 格式错", {**good, "deltas": [{"atom": [], "expect": "xyz"}]}),
        ("kind 非法", {**good, "deltas": [{"atom": [], "kind": "weird"}]}),
        ("原子 key 空", {**good, "graph0": {
            "atoms": {"": ["C", 0, 0, 3, 1, 0, 0]}, "bonds": {}}}),
        ("原子 key 含分隔符", {**good, "graph0": {
            "atoms": {"m|1": ["C", 0, 0, 3, 1, 0, 0]}, "bonds": {}}}),
        # ★ 2026-11-30 审计新增：这两项原来是「值存在才检查」，缺失被放过
        ("缺 provenance.source_file", {**good,
                                       "provenance": {"source_line": 1}}),
        ("meta.split 非法", {**good, "meta": {"split": "bogus"}}),
        ("delta 缺 expect", {**good, "deltas": [{"atom": [], "kind": "original"}]}),
        ("delta 缺 kind", {**good, "deltas": [{"atom": [], "expect": "a1b2c3d4"}]}),
        ("元素非法 Xx", {**good, "graph0": {
            "atoms": {"m1": ["Xx", 0, 0, 3, 1, 0, 0]}, "bonds": {}}}),
    ]
    for name, rec in bads:
        problems = validate_record(rec)
        if problems:
            ok(f"拒绝：{name}")
        else:
            bad(f"T6 未拒绝：{name}")


def t_chemical_fidelity(chains):
    print("\n=== T7. 化学保真（序列化后 signature 不变）===")
    n = 0
    fails = 0
    for chain_id, g0, deltas in chains[:200]:
        # 图往返后 signature 不变
        n += 1
        if g0.signature() != dict_to_graph(graph_to_dict(g0)).signature():
            fails += 1
        # 重放后末态与直接用原 Δ 得到的一致
        cur1 = g0
        cur2 = dict_to_graph(graph_to_dict(g0))
        for (d, exp, kind) in deltas:
            d2 = dict_to_delta(delta_to_dict(d, expect=exp, kind=kind))
            nxt1 = C.apply(cur1, d)
            nxt2 = C.apply(cur2, d2)
            if (nxt1 is None) != (nxt2 is None):
                fails += 1
                break
            if nxt1 is not None and nxt1.signature() != nxt2.signature():
                fails += 1
                break
            cur1, cur2 = nxt1, nxt2
    if fails == 0:
        ok(f"{n} 条链序列化前后化学行为完全等价")
    else:
        bad("T7 序列化改变了化学行为", f"{fails}/{n}")


# ---------------------------------------------------------------------------
def main():
    print("=" * 76)
    print("阶段 0 验收：格式往返")
    print("=" * 76)

    print("\n加载真实 FlowER 链 ...")
    chains = load_flower_chains(1000)
    print(f"  加载 {len(chains)} 条链，共 {sum(len(d) for _,_,d in chains)} 步")

    t_atom_roundtrip()
    t_graph_roundtrip(chains)
    t_delta_roundtrip(chains)

    with tempfile.TemporaryDirectory() as tmp:
        t_record_roundtrip(chains, tmp)
        t_sharding(chains, tmp)

    t_validate()
    t_chemical_fidelity(chains)

    print("\n" + "=" * 76)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    if ISSUES:
        print("\n未通过:")
        for n, d in ISSUES:
            print(f"  · {n}  {d}")
    print("=" * 76)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
