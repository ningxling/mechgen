# -*- coding: utf-8 -*-
"""P3 特征提取器：Graph → 节点/边/条件张量（numpy，框架无关）。

规范：P3输入特征§3/§6（F1–F9）、模型规范§3（张量 schema）。
核心不变量：
  F1 化学字段 roundtrip 精确（elem/charge/radical/n_h/isotope/chiral/键级/立体）；
  F2 原子顺序与 map_id 重编号不变（按规范秩排序，map_id 只作对应不作特征）；
  F7 缺失条件→unknown mask，不是数值0；
  F8 派生失败→fallback mask + 计数，不静默填真值。
词表只由 train 拟合（T11/F8）。零覆盖字段保留校验。
"""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import mechgen.core as C

# rdkit 懒代理：模块级定义代理对象（LOAD_GLOBAL 可找到），首次属性访问才导入 rdkit
# 并把全局替换为真模块。训练只用 FeatureVocab/常量/缓存张量，不触发；节点免 rdkit 可训练。
class _LazyChem:
    def __getattr__(self, name):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        g = globals()
        g["Chem"] = Chem; g["RDLogger"] = RDLogger; g["_PT"] = Chem.GetPeriodicTable()
        return getattr(Chem, name)
Chem = _LazyChem()

class _LazyPT:
    def __getattr__(self, name):
        from rdkit import Chem
        pt = Chem.GetPeriodicTable(); globals()["_PT"] = pt
        return getattr(pt, name)
_PT = _LazyPT()

FEATURE_VERSION = "p3-features-v1"

# 类别原子字段（来自 Graph，化学身份）
ATOM_CAT_FIELDS = ["elem", "charge", "radicals", "n_h", "isotope", "chiral",
                   "aromatic", "hybridization", "ring"]
# 数值原子字段（RDKit 派生，带 mask）
ATOM_NUM_FIELDS = ["mass", "period", "group", "electronegativity", "cov_radius",
                   "degree", "explicit_valence", "total_valence", "implicit_h",
                   "lone_pairs", "min_ring", "max_ring", "gasteiger",
                   "crippen_logp", "crippen_mr", "tpsa", "labute_asa"]
EDGE_CAT_FIELDS = ["order", "conjugated", "ring", "stereo", "aromatic"]

# _PT 不在模块级定义：首次访问经 __getattr__ 懒加载 rdkit 周期表
# 电负性（Pauling），代码可核对的静态表；缺失→unknown mask
_EN = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98, "P": 2.19,
       "S": 2.58, "Cl": 3.16, "Br": 2.96, "I": 2.66, "B": 2.04, "Si": 1.90,
       "Na": 0.93, "K": 0.82, "Li": 0.98, "Mg": 1.31, "Ca": 1.00, "Zn": 1.65,
       "Fe": 1.83, "Cu": 1.90, "Pd": 2.20, "Pt": 2.28, "Ni": 1.91}


@dataclass
class FeatureVocab:
    """类别字段词表；只由 train 拟合。未知值→0(unknown) 并计数。"""
    maps: Dict[str, Dict[Any, int]] = field(default_factory=dict)
    unk_count: Counter = field(default_factory=Counter)
    fitted: bool = False

    def fit(self, graphs: List[C.Graph]) -> "FeatureVocab":
        vals = {f: set() for f in ATOM_CAT_FIELDS}
        for g in graphs:
            rd = _safe_rdkit(g)
            for i, k in enumerate(_ordered_keys(g, rd)):
                a = g.atoms[k]
                cat = _atom_cat(g, k, rd, i)
                for f in ATOM_CAT_FIELDS:
                    vals[f].add(cat[f])
        for f in ATOM_CAT_FIELDS:
            # 0 留给 unknown；其余按确定序排序
            items = sorted(vals[f], key=lambda x: (str(type(x)), str(x)))
            self.maps[f] = {v: i + 1 for i, v in enumerate(items)}
        self.fitted = True
        return self

    def encode(self, f: str, v: Any) -> int:
        m = self.maps.get(f, {})
        if v in m:
            return m[v]
        self.unk_count[f] += 1
        return 0

    def to_json(self) -> Dict[str, Any]:
        return {"version": FEATURE_VERSION,
                "maps": {f: {str(k): v for k, v in m.items()} for f, m in self.maps.items()}}

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:16]


def _safe_rdkit(g: C.Graph) -> Optional[Chem.Mol]:
    try:
        m = C.to_rdkit(g)
        if m is not None:
            Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def _ordered_keys(g: C.Graph, rd: Optional[Chem.Mol]) -> List[str]:
    """map 无关的确定原子序：用 RDKit 规范秩；失败回退化学签名排序。

    规范秩不依赖 map_id 整数大小，重编号 map 不改顺序（F2）。
    """
    keys = list(g.atoms.keys())
    if rd is not None and rd.GetNumAtoms() == len(keys):
        # 在清除 map 的副本上算规范秩，保证 map_id 重编号不改顺序（F2）。
        try:
            rm = Chem.Mol(rd)
            for a in rm.GetAtoms():
                a.SetAtomMapNum(0)
            ranks = list(Chem.CanonicalRankAtoms(rm, breakTies=False))
            idx_keys = list(g.atoms.keys())
            # 同秩 tie-break 用化学特征（map 无关），不用 map 键字符串。
            def tie(i):
                a = g.atoms[idx_keys[i]]
                return (a.elem, a.charge, a.radicals, a.n_h, a.isotope, a.chiral)
            order = sorted(range(len(keys)), key=lambda i: (ranks[i], tie(i)))
            return [idx_keys[i] for i in order]
        except Exception:
            pass
    return sorted(keys, key=lambda k: (g.atoms[k].elem, g.atoms[k].charge,
                                       g.atoms[k].radicals, g.atoms[k].n_h,
                                       g.atoms[k].isotope, g.atoms[k].chiral, k))


def _atom_cat(g: C.Graph, k: str, rd: Optional[Chem.Mol], idx: int) -> Dict[str, Any]:
    a = g.atoms[k]
    aromatic = False
    hyb = "unknown"
    ring = False
    if rd is not None and idx < rd.GetNumAtoms():
        ra = rd.GetAtomWithIdx(idx)
        aromatic = ra.GetIsAromatic()
        hyb = str(ra.GetHybridization())
        ring = ra.IsInRing()
    return {"elem": a.elem, "charge": a.charge, "radicals": a.radicals,
            "n_h": a.n_h, "isotope": a.isotope, "chiral": a.chiral,
            "aromatic": aromatic, "hybridization": hyb, "ring": ring}


def graph_to_tensors(g: C.Graph, vocab: FeatureVocab) -> Dict[str, Any]:
    """Graph → 节点/边张量 + 化学字段保留（供 roundtrip）。"""
    rd = _safe_rdkit(g)
    keys = _ordered_keys(g, rd)
    n = len(keys)
    key_to_idx = {k: i for i, k in enumerate(keys)}
    fallback = Counter()

    node_cat = np.zeros((n, len(ATOM_CAT_FIELDS)), dtype=np.int64)
    node_num = np.zeros((n, len(ATOM_NUM_FIELDS)), dtype=np.float32)
    node_mask = np.zeros((n, len(ATOM_NUM_FIELDS)), dtype=bool)
    # 保留化学字段供 roundtrip（不进模型特征）
    core = {"keys": keys, "map_id": [g.atoms[k].map_id for k in keys],
            "elem": [g.atoms[k].elem for k in keys],
            "charge": [g.atoms[k].charge for k in keys],
            "radicals": [g.atoms[k].radicals for k in keys],
            "n_h": [g.atoms[k].n_h for k in keys],
            "isotope": [g.atoms[k].isotope for k in keys],
            "chiral": [g.atoms[k].chiral for k in keys]}

    rd_idx = {k: i for i, k in enumerate(g.atoms.keys())}
    for i, k in enumerate(keys):
        cat = _atom_cat(g, k, rd, rd_idx[k])
        for j, f in enumerate(ATOM_CAT_FIELDS):
            node_cat[i, j] = vocab.encode(f, cat[f])
        num, mask = _atom_num(g, k, rd, rd_idx[k], fallback)
        node_num[i] = num
        node_mask[i] = mask

    # 边（无向规范对，确定序）
    bond_pairs = sorted({tuple(sorted(p)) for p in g.bonds})
    ei, ej, ecat = [], [], []
    bond_core = []
    for (a, b) in bond_pairs:
        if a not in key_to_idx or b not in key_to_idx:
            continue
        order = g.bonds.get((a, b), g.bonds.get((b, a), 0))
        stereo = g.stereo_bonds.get((a, b), g.stereo_bonds.get((b, a), 0))
        ei.append(key_to_idx[a]); ej.append(key_to_idx[b])
        ra = rd.GetAtomWithIdx(rd_idx[a]) if rd is not None else None
        rb = rd.GetAtomWithIdx(rd_idx[b]) if rd is not None else None
        conj = False; ring = False; arom = False
        if rd is not None:
            bond = rd.GetBondBetweenAtoms(rd_idx[a], rd_idx[b])
            if bond is not None:
                conj = bond.GetIsConjugated(); ring = bond.IsInRing()
                arom = bond.GetIsAromatic()
        ecat.append([order, int(conj), int(ring), stereo, int(arom)])
        bond_core.append([a, b, order, stereo])
    edge_index = np.array([ei, ej], dtype=np.int64) if ei else np.zeros((2, 0), dtype=np.int64)
    edge_cat = np.array(ecat, dtype=np.int64) if ecat else np.zeros((0, len(EDGE_CAT_FIELDS)), dtype=np.int64)

    return {
        "version": FEATURE_VERSION,
        "node_x_cat": node_cat, "node_x_num": node_num, "node_num_mask": node_mask,
        "edge_index": edge_index, "edge_x_cat": edge_cat,
        "core": core, "bond_core": bond_core,
        "fallback": dict(fallback),
        "vocab_hash": vocab.content_hash(),
    }


def _atom_num(g, k, rd, idx, fallback) -> Tuple[np.ndarray, np.ndarray]:
    a = g.atoms[k]
    num = np.zeros(len(ATOM_NUM_FIELDS), dtype=np.float32)
    mask = np.zeros(len(ATOM_NUM_FIELDS), dtype=bool)
    # 静态元素属性（可核对）
    try:
        z = _PT.GetAtomicNumber(a.elem)
        num[0] = _PT.GetAtomicWeight(a.elem); mask[0] = True
        num[1] = _PT.GetNOuterElecs(a.elem); mask[1] = True  # 占位周期族信息
        num[2] = z; mask[2] = True
    except Exception:
        fallback["element_props"] += 1
    if a.elem in _EN:
        num[3] = _EN[a.elem]; mask[3] = True
    else:
        fallback["electronegativity"] += 1
    try:
        num[4] = _PT.GetRcovalent(a.elem); mask[4] = True
    except Exception:
        fallback["cov_radius"] += 1
    # 图派生
    deg = sum(1 for (i, j) in g.bonds if i == k or j == k)
    num[5] = deg; mask[5] = True
    bv = sum(o for (i, j), o in g.bonds.items() if i == k or j == k)
    num[6] = bv; mask[6] = True
    num[7] = bv + a.n_h; mask[7] = True
    num[8] = a.n_h; mask[8] = True
    # RDKit 派生（失败→mask False + fallback）
    if rd is not None and idx < rd.GetNumAtoms():
        ra = rd.GetAtomWithIdx(idx)
        try:
            num[9] = _lone_pairs(ra); mask[9] = True
        except Exception:
            fallback["lone_pairs"] += 1
        try:
            ri = rd.GetRingInfo()
            sizes = [len(r) for r in ri.AtomRings() if idx in r]
            num[10] = min(sizes) if sizes else 0; mask[10] = True
            num[11] = max(sizes) if sizes else 0; mask[11] = True
        except Exception:
            fallback["ring_size"] += 1
        try:
            num[12] = float(ra.GetProp("_GasteigerCharge")) if ra.HasProp("_GasteigerCharge") else 0.0
            mask[12] = ra.HasProp("_GasteigerCharge")
            if not mask[12]:
                fallback["gasteiger"] += 1
        except Exception:
            fallback["gasteiger"] += 1
    else:
        fallback["rdkit_derived"] += 1
    return num, mask


def _lone_pairs(ra) -> int:
    """形式孤对电子估计（非唯一共振式），失败由调用方记 fallback。"""
    from rdkit.Chem import rdchem
    n = ra.GetNumRadicalElectrons()
    # 简化：用周期表价电子 - 键级 - 电荷 - 自由基 估计，仅供首版诊断
    z = ra.GetAtomicNum()
    outer = _PT.GetNOuterElecs(ra.GetSymbol())
    bv = int(ra.GetExplicitValence())
    lp = max(0, (outer - bv - ra.GetFormalCharge() - n)) // 2
    return lp


def tensors_to_graph(t: Dict[str, Any]) -> C.Graph:
    """从保留的化学字段 roundtrip（F1）。模型特征不参与重建。"""
    core = t["core"]
    atoms = {}
    for i, k in enumerate(core["keys"]):
        atoms[k] = C.Atom(elem=core["elem"][i], charge=core["charge"][i],
                          radicals=core["radicals"][i], n_h=core["n_h"][i],
                          map_id=core["map_id"][i], isotope=core["isotope"][i],
                          chiral=core["chiral"][i])
    bonds = {}
    stereo = {}
    for (a, b, order, st) in t["bond_core"]:
        bonds[(a, b)] = order
        if st:
            stereo[(a, b)] = st
    return C.Graph(atoms=atoms, bonds=bonds, stereo_bonds=stereo)


def condition_tensors(conditions: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """条件张量；缺失→unknown mask（F7），不是数值0。"""
    fields = ["temperature", "time", "solvent", "reagent", "catalyst",
              "atmosphere", "pressure", "concentration", "addition_order", "workup"]
    avail = (conditions or {}).get("availability", "unknown")
    fields_data = (conditions or {}).get("fields", {}) or {}
    mask = np.zeros(len(fields), dtype=bool)
    present = avail not in ("unknown", "absent", None)
    for i, f in enumerate(fields):
        mask[i] = present and f in fields_data and fields_data[f] is not None
    return {"condition_mask": mask, "condition_availability": avail,
            "condition_fields": fields}
