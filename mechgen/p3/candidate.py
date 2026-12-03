# -*- coding: utf-8 -*-
"""P3 候选步：Δ 组装、顺序无关去重、apply_checked 执行、终态判等。

规范：模型规范§2.2/§4/§5（T4/T9/T10）。
核心不变量：
  T4 同一组编辑不同组合顺序 → 同一候选（去重）；
  T9 非法候选拒绝、重复 Δ/重复 next-state 合并；
  T10 终态用完整目标状态判等；空候选池不自动视为终止。
gold 注入只在独立 Oracle 路径（inject_gold_oracle），绝不进入主训练/排序输入。
首版动作 = 键级 + 电荷 + 自由基（用户决策2）；其余标 unsupported_action。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

class _LazyChem:
    def __getattr__(self, name):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        g = globals(); g["Chem"] = Chem; g["RDLogger"] = RDLogger
        return getattr(Chem, name)
Chem = _LazyChem()
import mechgen.core as C

# 首版支持的动作类型（用户决策2）
SUPPORTED_ACTIONS = {"bond_order", "charge", "radical"}


@dataclass
class CandidateStep:
    delta: C.Delta
    next_state: Optional[C.Graph]
    valid: bool
    problems: List[str] = field(default_factory=list)
    terminal_match: bool = False
    unsupported: List[str] = field(default_factory=list)
    source: str = "proposal"          # proposal / oracle（oracle 仅诊断）
    delta_key: Tuple = ()


def canonical_delta_key(d: C.Delta) -> Tuple:
    """Δ 的顺序无关规范键（T4）：排序后的编辑集合。"""
    atom = tuple(sorted((k, c, r, nh) for (k, c, r, nh) in d.atom_changes))
    bond = tuple(sorted((min(i, j), max(i, j), o) for (i, j, o) in d.bond_changes))
    add = tuple(sorted(d.added_atoms.keys()))
    rem = tuple(sorted(d.removed_atoms))
    chiral = tuple(sorted(d.chiral_changes))
    iso = tuple(sorted(d.isotope_changes))
    stereo = tuple(sorted((min(i, j), max(i, j), v) for (i, j, v) in d.stereo_changes))
    return (atom, bond, add, rem, chiral, iso, stereo)


def unsupported_actions(d: C.Delta) -> List[str]:
    """首版不支持的动作（零覆盖）：add/del/chiral/iso/stereo/dir。"""
    out = []
    if d.added_atoms:
        out.append("add_atom")
    if d.removed_atoms:
        out.append("remove_atom")
    if d.chiral_changes:
        out.append("chiral")
    if d.isotope_changes:
        out.append("isotope")
    if d.stereo_changes:
        out.append("stereo")
    if d.dir_changes:
        out.append("bond_dir")
    return out


def _chem_identity(g: C.Graph) -> Optional[str]:
    """去 map 的规范异构 SMILES（化学身份，map 无关），用于终态判等。"""
    try:
        m = C.to_rdkit(g)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def execute_candidate(g: C.Graph, d: C.Delta,
                      target: Optional[C.Graph] = None,
                      source: str = "proposal") -> CandidateStep:
    """执行 Δ 得下一状态并校验；终态判等用完整目标化学身份。"""
    key = canonical_delta_key(d)
    unsup = unsupported_actions(d)
    nxt, problems = C.apply_checked(g, d, strict_valence=False)
    valid = nxt is not None and not problems
    terminal = False
    if valid and target is not None:
        ni, ti = _chem_identity(nxt), _chem_identity(target)
        terminal = ni is not None and ni == ti
    return CandidateStep(delta=d, next_state=nxt, valid=valid,
                         problems=list(problems or []), terminal_match=terminal,
                         unsupported=unsup, source=source, delta_key=key)


def dedup_candidates(cands: List[CandidateStep]) -> List[CandidateStep]:
    """T4/T9：先按 Δ 规范键去重，再按 next-state 化学身份去重。

    保留每个唯一 next-state 的第一个候选；非法候选不参与 next-state 去重。
    """
    seen_delta = set()
    seen_state = set()
    out: List[CandidateStep] = []
    for c in cands:
        if c.delta_key in seen_delta:
            continue
        seen_delta.add(c.delta_key)
        if not c.valid or c.next_state is None:
            out.append(c)            # 非法候选保留供诊断，但不算有效池
            continue
        # 与 clean 评估（完整下一状态签名）同口径。
        # _chem_identity 的芳香 SMILES 会把不同 Kekulé 布局合并，错误丢弃表格中独立的状态。
        ident = c.next_state.signature()
        if ident is not None and ident in seen_state:
            continue
        if ident is not None:
            seen_state.add(ident)
        out.append(c)
    return out


def inject_gold_oracle(g: C.Graph, gold_next: C.Graph,
                       target: Optional[C.Graph] = None) -> CandidateStep:
    """Oracle 诊断专用：由 gold 下一状态反推 Δ 注入候选池。

    ★ 绝不进入主训练/排序输入特征；只用于单独的 Oracle 排序诊断（规范§0.4）。
    """
    d = C.diff(g, gold_next)
    return execute_candidate(g, d, target=target, source="oracle")


def assemble_delta(atom_edits: List[Tuple[str, int, int, int]],
                   bond_edits: List[Tuple[str, str, int]]) -> C.Delta:
    """从提议的编辑集合组装 Δ（首版只键级+电荷+自由基）。

    n_h 固定保留传入值（FlowER 恒0）；编辑集合排序保证顺序无关。
    """
    return C.Delta(
        atom_changes=sorted(atom_edits),
        bond_changes=sorted((min(i, j), max(i, j), o) for (i, j, o) in bond_edits),
    )
