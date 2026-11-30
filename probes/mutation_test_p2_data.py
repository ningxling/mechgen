# -*- coding: utf-8 -*-
"""验证器自身的有效性测试（mutation testing）。

## 为什么必须做

一个"永远报通过"的验证器毫无价值。必须先证明它**能抓到错误**。

本脚本对一条真实记录注入各类错误，看 `verify_selfconsistency` 的
核心判据（apply 后 signature == expect）能否发现。

## 注入的错误

| 编号 | 错误 | 预期 |
|---|---|---|
| M1 | 篡改 expect | 必须被抓 |
| M2 | 篡改 Δ 的键级（1→2） | 必须被抓 |
| M3 | 删掉 Δ 里一个键变化 | 必须被抓 |
| M4 | 改 Δ 里原子电荷 | 必须被抓 |
| M5 | 改 Δ 里 n_h | 必须被抓（但 FlowER 不改 n_h，见注）|
| M6 | 删掉 Δ 里一个原子变化 | 必须被抓 |
| M7 | 把 Δ 的 expect 改成另一条链的 | 必须被抓 |
| M8 | 清空 deltas 但保留 status=ok | 必须被抓（n_steps 不符）|

## 已知盲区（要如实记录）

- **M5（n_h）**：FlowER 是显式 H，n_h 恒为 0，所以这条错误
  可能抓不到——这是数据的性质，不是验证器的缺陷，但必须标注。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph, expect_of

DATA_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def core_check(rec: Dict[str, Any]) -> List[str]:
    """verify_selfconsistency 的核心判据。返回问题列表。"""
    problems: List[str] = []
    if not rec.get("graph0"):
        return problems
    deltas = rec.get("deltas") or []
    if rec.get("n_steps") != len(deltas):
        problems.append(f"n_steps={rec.get('n_steps')} != len(deltas)={len(deltas)}")
    cur = dict_to_graph(rec["graph0"])
    for i, d in enumerate(deltas):
        dd = dict_to_delta(d)
        nxt, probs = C.apply_checked(cur, dd, strict_valence=False)
        if nxt is None:
            problems.append(f"step{i}: apply 失败 {probs[:1]}")
            break
        if expect_of(nxt) != d.get("expect"):
            problems.append(
                f"step{i}: expect 不符 ({expect_of(nxt)[:6]} != {str(d.get('expect'))[:6]})")
        cur = nxt
    return problems


def pick_record(min_steps: int = 3) -> Dict[str, Any]:
    for rec in read_split(DATA_DIR, "val"):
        if rec.get("status") == "ok" and rec.get("graph0") \
                and len(rec.get("deltas") or []) >= min_steps:
            return copy.deepcopy(rec)
    raise RuntimeError("找不到合适的记录")


def main():
    rec = pick_record()
    print(f"基准记录: {rec['chain_id']}  {len(rec['deltas'])} 步")

    base = core_check(rec)
    print(f"  原始数据问题数: {len(base)}"
          + (f"  {base[:2]}" if base else "  ✓ 干净"))
    if base:
        print("  ⚠ 基准记录本身有问题，换个思路：用前 2 步")
        rec["deltas"] = rec["deltas"][:2]
        rec["n_steps"] = 2
        base = core_check(rec)
        print(f"  截断后问题数: {len(base)}")

    # 找一个有 bond_changes 的步
    step_with_bond = None
    for i, d in enumerate(rec["deltas"]):
        if d.get("bond"):
            step_with_bond = i
            break
    step_with_atom = None
    for i, d in enumerate(rec["deltas"]):
        if d.get("atom"):
            step_with_atom = i
            break

    results = []

    def run(name: str, mutate, expect_caught: bool = True):
        m = copy.deepcopy(rec)
        note = mutate(m)
        probs = core_check(m)
        caught = len(probs) > len(base)
        ok = (caught == expect_caught)
        results.append((name, caught, expect_caught, ok, note, probs[:1]))
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name:32} 抓到={caught}  期望={expect_caught}"
              + (f"  ({note})" if note else ""))

    # M1 篡改 expect
    def m1(m):
        m["deltas"][0]["expect"] = "deadbeef"
    run("M1 篡改 expect", m1)

    # M2 篡改键级
    if step_with_bond is not None:
        def m2(m, i=step_with_bond):
            b = m["deltas"][i]["bond"]
            old = b[0][2]
            b[0][2] = 2 if old == 1 else 1
        run(f"M2 篡改第{step_with_bond}步键级", m2)

    # M3 删一个键变化
    if step_with_bond is not None and \
            len(rec["deltas"][step_with_bond]["bond"]) > 1:
        def m3(m, i=step_with_bond):
            m["deltas"][i]["bond"].pop()
        run(f"M3 删第{step_with_bond}步一个键变化", m3)

    # M4 改原子电荷
    if step_with_atom is not None:
        def m4(m, i=step_with_atom):
            a = m["deltas"][i]["atom"]
            a[0][1] = a[0][1] + 1
        run(f"M4 改第{step_with_atom}步原子电荷", m4)

        # M5 改 n_h
        def m5(m, i=step_with_atom):
            a = m["deltas"][i]["atom"]
            a[0][3] = a[0][3] + 1
        run(f"M5 改第{step_with_atom}步 n_h", m5)

        # M6 删一个原子变化
        if len(rec["deltas"][step_with_atom]["atom"]) > 1:
            def m6(m, i=step_with_atom):
                m["deltas"][i]["atom"].pop()
            run(f"M6 删第{step_with_atom}步一个原子变化", m6)

    # M7 把 expect 换成另一条链的
    other = None
    for r2 in read_split(DATA_DIR, "val"):
        if r2.get("deltas") and r2["chain_id"] != rec["chain_id"] \
                and r2["deltas"][0].get("expect") \
                != rec["deltas"][0].get("expect"):
            other = r2
            break
    if other:
        def m7(m):
            m["deltas"][0]["expect"] = other["deltas"][0]["expect"]
        run("M7 换成别的链的 expect", m7)

    # M8 清空 deltas
    def m8(m):
        m["deltas"] = []
    run("M8 清空 deltas（n_steps 不符）", m8)

    print("\n" + "=" * 70)
    caught_n = sum(1 for r in results if r[1])
    print(f"注入 {len(results)} 类错误，抓到 {caught_n} 类")
    missed = [r for r in results if not r[3]]
    if missed:
        print("未能按预期处理:")
        for name, caught, exp, ok, note, probs in missed:
            print(f"  {name}: 抓到={caught} 期望={exp} {probs}")
    else:
        print("✓ 全部按预期")
    return 0 if not missed else 1


if __name__ == "__main__":
    sys.exit(main())
