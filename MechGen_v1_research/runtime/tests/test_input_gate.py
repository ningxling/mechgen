"""闭壳层入口闸回归测试（零 torch）。

验证两件事：
  1. 随包发布的 6 个示例的初末态都仍然被 check_source 接受（本闸不改变合法输入的行为）；
  2. 隐藏自由基（E 为奇数）与超八隅的第二周期原子被 check_source 明确拒绝。

运行：
    cd MechGen_v1_research/runtime && python tests/test_input_gate.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from mechgen_v1.localize import check_source  # noqa: E402
from mechgen_v1.state_comparator import electron_count, filter_problems  # noqa: E402
from mechgen_v1.terminal import decode  # noqa: E402

assert "torch" not in sys.modules, "input gate test must remain zero-torch"

EXAMPLES = HERE.parent / "examples"

# •CH3：radicals 字段全为 0，但 C 的 E = 4 + 3 - 0 = 7（奇数），是隐藏自由基。
RADICAL_METHYL = {
    "atoms": [
        ["m1", "C", 0, 0, 0, 1, 0, 0],
        ["m2", "H", 0, 0, 0, 2, 0, 0],
        ["m3", "H", 0, 0, 0, 3, 0, 0],
        ["m4", "H", 0, 0, 0, 4, 0, 0],
    ],
    "bonds": [["m1", "m2", 1], ["m1", "m3", 1], ["m1", "m4", 1]],
    "stereo": [],
}

# 超八隅的第二周期原子：C(-1) 带 5 根单键，E = 4 + 5 + 1 = 10 > 8。
OVER_OCTET_CARBON = {
    "atoms": [
        ["m1", "C", -1, 0, 0, 1, 0, 0],
        ["m2", "H", 0, 0, 0, 2, 0, 0],
        ["m3", "H", 0, 0, 0, 3, 0, 0],
        ["m4", "H", 0, 0, 0, 4, 0, 0],
        ["m5", "H", 0, 0, 0, 5, 0, 0],
        ["m6", "H", 0, 0, 0, 6, 0, 0],
    ],
    "bonds": [["m1", "m2", 1], ["m1", "m3", 1], ["m1", "m4", 1], ["m1", "m5", 1], ["m1", "m6", 1]],
    "stereo": [],
}


def main() -> None:
    fails = []

    for path in sorted(EXAMPLES.glob("*.json")):
        obj = json.loads(path.read_bytes())
        for side in ("initial", "goal"):
            g = decode(obj[side])
            if filter_problems(g):
                fails.append(f"{path.name}:{side} 不应被判为开壳层: {filter_problems(g)}")
                continue
            try:
                check_source(g)
            except ValueError as exc:
                fails.append(f"{path.name}:{side} 合法输入被拒: {exc}")
    print(f"EXAMPLES_ACCEPTED_OK n={len(list(EXAMPLES.glob('*.json'))) * 2}")

    for name, payload, expect in (
        ("radical_methyl", RADICAL_METHYL, "奇数"),
        ("over_octet_carbon", OVER_OCTET_CARBON, "八隅"),
    ):
        g = decode(payload)  # decode 本身不管电子数，这一步仍应通过
        problems = filter_problems(g)
        if not problems:
            fails.append(f"{name}: filter_problems 未报告问题")
            continue
        if expect not in problems[0]:
            fails.append(f"{name}: 问题描述意外: {problems}")
        try:
            check_source(g)
        except ValueError as exc:
            if "NOT_CLOSED_SHELL" not in str(exc):
                fails.append(f"{name}: 拒绝原因意外: {exc}")
        else:
            fails.append(f"{name}: check_source 未拒绝（E={electron_count(g, 'm1')}）")
    print("OPEN_SHELL_REJECTED_OK")

    if fails:
        for f in fails:
            print("FAIL:", f)
        raise SystemExit(1)
    print("INPUT_GATE_SELF_TEST_OK")


if __name__ == "__main__":
    main()
