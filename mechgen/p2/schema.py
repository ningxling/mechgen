# -*- coding: utf-8 -*-
"""P2 数据格式：序列化 / 反序列化 / 校验。

格式规范见 docs/format_spec.md。

## 设计原则

1. **往返无损**：serialize → deserialize 后必须与原对象 signature 相同
2. **紧凑**：原子用 7 元数组而非对象；键用 "i|j" 字符串
3. **可校验**：每条 Δ 带 expect 校验位；validate 能独立发现格式错误
4. **不做化学**：本模块只管打包解包，化学语义由 core.py 负责

## 与 core.py 的分工

    core.py    ：Graph / Delta 的语义 + apply_checked（化学正确性）
    schema.py  ：二者与 JSON 可序列化结构的映射（数据管道）
    io.py      ：流式读写 + 分片（存储）
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from mechgen.core import Atom, Delta, Graph

FORMAT_VERSION = 1

# 状态枚举
#   ok               全部解析成功且全链连续
#   continuity_break 有断裂，但每步都能解析、能生成 Δ（记录仍可重放）
#   parse_fail       有分子解析失败
#   delta_fail       Δ 生成后 apply 不回去
#   check_fail       化学校验失败（元素/电荷/价态）
#   empty            没有有效步（全是空步或全解析失败）
#   special_block    非机理的聚合块（链号非数字，如 PC/PM/RS/RC）
STATUSES = ("ok", "continuity_break", "parse_fail", "delta_fail",
            "check_fail", "empty", "special_block", "map_conflict")

# Δ 的 kind
# ★ schema 不能 import io（io 依赖 schema，会成环），
#   所以这里自己定义 split 集合；两边必须一致，由 selftest 校验。
SPLITS = ("train", "val", "test")
DELTA_KINDS = ("original", "bridge")

_BOND_SEP = "|"
_HEX8 = re.compile(r"^[0-9a-f]{8}$")


class SchemaError(Exception):
    """格式错误（不是化学错误）。"""


# ---------------------------------------------------------------------------
# Atom
# ---------------------------------------------------------------------------
def atom_to_list(a: Atom) -> List[Any]:
    """Atom → [elem, charge, radicals, n_h, map_id, isotope, chiral]"""
    return [a.elem, a.charge, a.radicals, a.n_h, a.map_id, a.isotope, a.chiral]


def list_to_atom(x: List[Any]) -> Atom:
    if not isinstance(x, (list, tuple)) or len(x) != 7:
        raise SchemaError(f"原子数组必须是 7 项，得到 {x!r}")
    return Atom(
        elem=str(x[0]), charge=int(x[1]), radicals=int(x[2]), n_h=int(x[3]),
        map_id=int(x[4]), isotope=int(x[5]), chiral=int(x[6]),
    )


# ---------------------------------------------------------------------------
# 键 key（"i|j" ↔ (i, j)）
# ---------------------------------------------------------------------------
def _key_str(i: str, j: str) -> str:
    a, b = (i, j) if i <= j else (j, i)
    return f"{a}{_BOND_SEP}{b}"


def _key_pair(s: str) -> Tuple[str, str]:
    parts = s.split(_BOND_SEP)
    if len(parts) != 2:
        raise SchemaError(f"键 key 格式错误（应为 'i|j'）: {s!r}")
    return parts[0], parts[1]


def _check_atom_key(k: Any, where: str = "") -> str:
    """原子 key 必须是非空字符串且不含分隔符。"""
    if not isinstance(k, str):
        raise SchemaError(f"{where} 原子 key 必须是字符串，得到 {type(k).__name__}")
    if not k or not k.strip():
        raise SchemaError(f"{where} 原子 key 不能为空或纯空白: {k!r}")
    if _BOND_SEP in k:
        raise SchemaError(f"{where} 原子 key 不能含 '{_BOND_SEP}': {k!r}")
    return k


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def graph_to_dict(g: Graph) -> Dict[str, Any]:
    """Graph → 可 JSON 化 dict。"""
    out: Dict[str, Any] = {
        "atoms": {k: atom_to_list(v) for k, v in g.atoms.items()},
        "bonds": {_key_str(i, j): o for (i, j), o in g.bonds.items()},
    }
    # 可选字段：空则省略，省空间
    if g.stereo_bonds:
        out["stereo_bonds"] = {_key_str(i, j): v
                               for (i, j), v in g.stereo_bonds.items()}
    if g.stereo_atoms:
        out["stereo_atoms"] = {_key_str(i, j): [a1, a2]
                               for (i, j), (a1, a2) in g.stereo_atoms.items()}
    if g.bond_dirs:
        # bond_dirs 是**有向**的，不能排序
        out["bond_dirs"] = {f"{i}{_BOND_SEP}{j}": v
                            for (i, j), v in g.bond_dirs.items()}
    return out


def dict_to_graph(d: Dict[str, Any]) -> Graph:
    """dict → Graph。"""
    if not isinstance(d, dict):
        raise SchemaError("graph 必须是 dict")
    if "atoms" not in d or "bonds" not in d:
        raise SchemaError("graph 必须含 atoms 与 bonds")

    atoms: Dict[str, Atom] = {}
    for k, v in d["atoms"].items():
        atoms[_check_atom_key(k, "graph.atoms")] = list_to_atom(v)

    bonds: Dict[Tuple[str, str], int] = {}
    for ks, o in d["bonds"].items():
        i, j = _key_pair(ks)
        for x in (i, j):
            if x not in atoms:
                raise SchemaError(f"bond {ks!r} 引用了不存在的原子 {x!r}")
        if int(o) not in (1, 2, 3):
            raise SchemaError(f"bond {ks!r} 键级非法: {o!r}")
        bonds[(i, j)] = int(o)

    stereo_bonds: Dict[Tuple[str, str], int] = {}
    for ks, v in (d.get("stereo_bonds") or {}).items():
        i, j = _key_pair(ks)
        stereo_bonds[(i, j)] = int(v)

    stereo_atoms: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for ks, v in (d.get("stereo_atoms") or {}).items():
        i, j = _key_pair(ks)
        if not (isinstance(v, (list, tuple)) and len(v) == 2):
            raise SchemaError(f"stereo_atoms[{ks!r}] 必须是 2 元组")
        stereo_atoms[(i, j)] = (str(v[0]), str(v[1]))

    bond_dirs: Dict[Tuple[str, str], int] = {}
    for ks, v in (d.get("bond_dirs") or {}).items():
        i, j = _key_pair(ks)       # 有向：不排序
        bond_dirs[(i, j)] = int(v)

    return Graph(atoms, bonds, stereo_bonds, stereo_atoms, bond_dirs)


# ---------------------------------------------------------------------------
# Delta
# ---------------------------------------------------------------------------
def delta_to_dict(d: Delta, expect: Optional[str] = None,
                  kind: Optional[str] = None) -> Dict[str, Any]:
    """Delta → 可 JSON 化 dict。空字段省略。"""
    out: Dict[str, Any] = {}

    if d.atom_changes:
        out["atom"] = [[k, c, r, nh] for (k, c, r, nh) in d.atom_changes]
    if d.bond_changes:
        out["bond"] = [[i, j, o] for (i, j, o) in d.bond_changes]
    if d.added_atoms:
        out["add"] = {k: atom_to_list(v) for k, v in d.added_atoms.items()}
    if d.removed_atoms:
        out["del"] = list(d.removed_atoms)
    if d.chiral_changes:
        out["chiral"] = [[k, v] for (k, v) in d.chiral_changes]
    if d.isotope_changes:
        out["iso"] = [[k, v] for (k, v) in d.isotope_changes]
    if d.stereo_changes:
        out["stereo"] = [[i, j, v] for (i, j, v) in d.stereo_changes]
    if d.dir_changes:
        # 有向：不排序
        out["dir"] = [[i, j, v] for (i, j, v) in d.dir_changes]

    if expect is not None:
        out["expect"] = expect
    if kind is not None:
        out["kind"] = kind
    return out


def dict_to_delta(d: Dict[str, Any]) -> Delta:
    """dict → Delta。"""
    if not isinstance(d, dict):
        raise SchemaError("delta 必须是 dict")

    def _rows(name: str, n: int) -> List[list]:
        raw = d.get(name) or []
        if not isinstance(raw, list):
            raise SchemaError(f"delta.{name} 必须是数组")
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise SchemaError(f"delta.{name} 的每项必须是 {n} 元组: {row!r}")
        return [list(r) for r in raw]

    atom_changes = [(str(k), int(c), int(rad), int(nh))
                    for (k, c, rad, nh) in _rows("atom", 4)]
    bond_changes = [(str(i), str(j), int(o))
                    for (i, j, o) in _rows("bond", 3)]
    chiral_changes = [(str(k), int(v)) for (k, v) in _rows("chiral", 2)]
    isotope_changes = [(str(k), int(v)) for (k, v) in _rows("iso", 2)]
    stereo_changes = [(str(i), str(j), int(v)) for (i, j, v) in _rows("stereo", 3)]
    dir_changes = [(str(i), str(j), int(v)) for (i, j, v) in _rows("dir", 3)]

    added_atoms: Dict[str, Atom] = {}
    for k, v in (d.get("add") or {}).items():
        added_atoms[_check_atom_key(k, "delta.add")] = list_to_atom(v)

    removed_atoms = [str(k) for k in (d.get("del") or [])]

    return Delta(
        atom_changes=atom_changes,
        bond_changes=bond_changes,
        added_atoms=added_atoms,
        removed_atoms=removed_atoms,
        chiral_changes=chiral_changes,
        isotope_changes=isotope_changes,
        stereo_changes=stereo_changes,
        dir_changes=dir_changes,
    )


# ---------------------------------------------------------------------------
# 记录级
# ---------------------------------------------------------------------------
def make_record(chain_id: str, status: str, graph0: Optional[Graph],
                deltas: List[Tuple[Delta, Optional[str], str]],
                provenance: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """组装一条链记录。

    Args:
        deltas: [(Delta, expect, kind), ...]
                kind 是 "original" 或 "bridge"

    ★ 在**构造时**就校验必填字段（2026-11-30 审计）：
      原实现只是把 provenance/meta 原样塞进去，漏填了要等到
      validate_record 才发现——而 validate_record 只被 ChainWriter 调用，
      所以「构造一条坏记录但不写盘」的路径完全没人管。
      在这里当场报错，问题会停在离 bug 最近的地方。
    """
    if not isinstance(provenance, dict):
        raise SchemaError("provenance 必须是 dict")
    if not provenance.get("source_file"):
        raise SchemaError("provenance.source_file 必填且不能为空")
    if not isinstance(meta, dict):
        raise SchemaError("meta 必须是 dict")
    if meta.get("split") not in SPLITS:
        raise SchemaError(
            f"meta.split 必须是 {SPLITS} 之一，得到 {meta.get('split')!r}")

    rec: Dict[str, Any] = {
        "v": FORMAT_VERSION,
        "chain_id": chain_id,
        "status": status,
        "n_steps": len(deltas),
        "provenance": provenance,
        "meta": meta,
    }
    if graph0 is not None:
        rec["graph0"] = graph_to_dict(graph0)
    rec["deltas"] = [delta_to_dict(d, expect=e, kind=k)
                     for (d, e, k) in deltas]
    return rec


def record_to_parts(rec: Dict[str, Any]
                    ) -> Tuple[Optional[Graph], List[Tuple[Delta, str]]]:
    """记录 → (graph0, [(Delta, expect), ...])。"""
    g0 = dict_to_graph(rec["graph0"]) if rec.get("graph0") else None
    out = []
    for d in rec.get("deltas") or []:
        out.append((dict_to_delta(d), d.get("expect", "")))
    return g0, out


def validate_record(rec: Dict[str, Any]) -> List[str]:
    """校验一条记录。返回问题列表；空表示通过。"""
    bad: List[str] = []

    if not isinstance(rec, dict):
        return ["记录必须是 dict"]

    if rec.get("v") != FORMAT_VERSION:
        bad.append(f"版本不支持: {rec.get('v')!r}（本代码支持 {FORMAT_VERSION}）")
        return bad        # 版本不对，后续检查没有意义

    if not isinstance(rec.get("chain_id"), str) or not rec["chain_id"]:
        bad.append("chain_id 缺失或非字符串")

    status = rec.get("status")
    if status not in STATUSES:
        bad.append(f"status 非法: {status!r}（应为 {STATUSES}）")

    deltas = rec.get("deltas")
    if not isinstance(deltas, list):
        bad.append("deltas 必须是数组")
        deltas = []

    if rec.get("n_steps") != len(deltas):
        bad.append(f"n_steps={rec.get('n_steps')} 与 deltas 长度 {len(deltas)} 不符")

    if status == "ok":
        if not rec.get("graph0"):
            bad.append("status=ok 但缺 graph0")
        if not deltas:
            bad.append("status=ok 但 deltas 为空")

    # graph0
    if rec.get("graph0"):
        try:
            g = dict_to_graph(rec["graph0"])
            if not g.atoms:
                bad.append("graph0 没有原子")
            else:
                # ★ 立体字段的引用完整性（审计 I6）：
                #   dict_to_graph 只保证 "bonds 两端在 atoms 里"，
                #   但 stereo_bonds/bond_dirs 引用的键是否存在、取值是否合法，
                #   要靠 core 的检查。幽灵标记会污染 signature，必须在入口拦。
                stereo_bad = _core_check_stereo(g)
                if stereo_bad:
                    bad.append("graph0 立体字段非法: " + "; ".join(stereo_bad[:3]))
                # ★ 原子字段合法性（2026-11-30 审计）：
                #   dict_to_graph 只检查「字段数量和类型能转」，不检查语义。
                #   实测 "Xx" 这种不存在的元素能一路通过——因为
                #   check_atom_fields 里元素不在白名单时**跳过所有检查**。
                #   现在 check_atom_fields 会拒绝未知元素，这里必须真的调用它。
                atom_bad = _core_check_atom_fields(g)
                if atom_bad:
                    bad.append("graph0 原子字段非法: " + "; ".join(atom_bad[:3]))
        except SchemaError as e:
            bad.append(f"graph0 解析失败: {e}")
        except Exception as e:
            # ★ 不能用 SchemaError 之外的类型漏出去（审计 I6）：
            #   实测 int("x") 会抛 ValueError，导致 validate 崩溃而非返回问题列表。
            bad.append(f"graph0 解析异常: {type(e).__name__}: {e}")

    # deltas
    for i, d in enumerate(deltas):
        if not isinstance(d, dict):
            bad.append(f"deltas[{i}] 必须是 dict")
            continue
        try:
            dict_to_delta(d)
        except SchemaError as e:
            bad.append(f"deltas[{i}] 解析失败: {e}")
            continue
        except Exception as e:
            bad.append(f"deltas[{i}] 解析异常: {type(e).__name__}: {e}")
            continue
        # ★ expect 与 kind **必须存在**（2026-11-30 审计）：
        #   原实现是 `if exp is not None and ...`，即缺失时直接跳过——
        #   结果是「少了 expect 的 Δ」被当成合法记录写进磁盘。
        #   expect 是重放校验的唯一依据，kind 决定训练/评测怎么用它，
        #   两者都是必填，不能因为「值是 None」就放过。
        if "expect" not in d:
            bad.append(f"deltas[{i}] 缺 expect 字段（重放校验必需）")
        else:
            exp = d.get("expect")
            if not (isinstance(exp, str) and _HEX8.match(exp)):
                bad.append(
                    f"deltas[{i}].expect 必须是 8 位十六进制: {exp!r}")
        if "kind" not in d:
            bad.append(f"deltas[{i}] 缺 kind 字段（训练/评测必需）")
        else:
            kind = d.get("kind")
            if kind not in DELTA_KINDS:
                bad.append(
                    f"deltas[{i}].kind 非法: {kind!r}（应为 {DELTA_KINDS}）")

    # ★ provenance / meta 的必填字段（2026-11-30 审计）：
    #   原实现完全不检查这两个字典。它们决定「数据从哪来、怎么用」，
    #   缺了就没法追溯，也无法按 split 正确划分。
    prov = rec.get("provenance")
    if not isinstance(prov, dict):
        bad.append("provenance 必须是 dict")
    else:
        if not isinstance(prov.get("source_file"), str) or not prov["source_file"]:
            bad.append("provenance.source_file 缺失或为空")

    meta = rec.get("meta")
    if not isinstance(meta, dict):
        bad.append("meta 必须是 dict")
    else:
        if meta.get("split") not in SPLITS:
            bad.append(
                f"meta.split 非法: {meta.get('split')!r}（应为 {SPLITS}）")

    return bad


def _core_check_stereo(g: Graph) -> List[str]:
    """调用 core.check_stereo_fields。

    ★ 不再用 try/except 吞掉一切（2026-11-30 审计）：
      原实现 `except Exception: return []` 意味着「core 检查挂了 → 认为没问题」，
      是最危险的降级方向：检查失效时数据被当作干净放行。
      现在让 ImportError 与异常都向上传播——这是内部模块，不该缺函数；
      真的缺了，说明安装/导入出了问题，必须暴露。
    """
    from mechgen.core import check_stereo_fields
    return check_stereo_fields(g)


def _core_check_atom_fields(g: Graph) -> List[str]:
    """调用 core.check_atom_fields（元素白名单、字段范围等）。

    导入失败时**返回空列表并记日志**是危险的（会让坏数据静默通过），
    但 schema 层不应因为 core 的一个可选检查而整体崩溃。
    权衡：这里只捕获 ImportError（真的没有这个函数），
    其它异常一律上抛——那是 core 的 bug，必须暴露。
    """
    from mechgen.core import check_atom_fields          # ImportError 会向上传播
    return check_atom_fields(g)


def expect_of(g: Graph, signature: Optional[str] = None) -> str:
    """生成 Δ 的校验位：目标状态 signature 的前 8 字符。

    Args:
        signature: 若调用方已经算过，传进来可省一次 O(n log n) 的排序。
    """
    import hashlib
    sig = signature if signature is not None else g.signature()
    return hashlib.sha256(sig.encode()).hexdigest()[:8]
