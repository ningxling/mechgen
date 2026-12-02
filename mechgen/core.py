# -*- coding: utf-8 -*-
"""P0 地基：带显式 H 的分子图表示 + Δ（差量）

设计依据（设计文档V2.md）：
  1. 图是唯一真相：原子 + 键 + 电荷 + 自旋 + 显式 H（带 map 编号）
  2. 键级只有 1 / 2 / 3（Kekulé 主控），不含 1.5
  3. 芳香标记是派生布尔，按共轭体系判（不存）
  4. 孤对 / 空轨道 / π 一律现算，不存
  5. Δ 必须含 n_h，否则重建率从 97.8% 掉到 34.8%

注意：Δ 的原子键用「map 号」而非原子索引 —— 索引会在不同状态间漂移。
未带 map 的原子（通常是普通 H）用 "#idx" 作键，导入时按固定顺序编号保证可复现。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# rdkit 懒代理：训练只用 Graph/dict_to_graph/apply_checked（纯 Python），不触发导入；
# to_rdkit/from_rdkit 等首次访问 Chem 时才导入。节点免 rdkit 可训练。
class _LazyChem:
    def __getattr__(self, name):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        g = globals(); g["Chem"] = Chem; g["RDLogger"] = RDLogger
        ps = Chem.SmilesParserParams(); ps.removeHs = False; g["_PS_NOH"] = ps
        return getattr(Chem, name)
Chem = _LazyChem()

class _LazyPS:
    def __getattr__(self, name):
        from rdkit import Chem
        ps = Chem.SmilesParserParams(); ps.removeHs = False
        globals()["_PS_NOH"] = ps
        return getattr(ps, name)
    def __setattr__(self, name, value):
        from rdkit import Chem
        ps = Chem.SmilesParserParams(); ps.removeHs = False
        globals()["_PS_NOH"] = ps
        setattr(ps, name, value)
_PS_NOH = _LazyPS()

BondKey = Tuple[str, str]

# 立体信息恢复失败计数（2026-11-30）：用于监控「E/Z 是否被静默丢弃」。
# to_rdkit 不因立体恢复失败而整体返回 None（那会更隐蔽），
# 而是累加这个计数并发警告；测试里可断言它为 0。
_STEREO_RESTORE_FAILS = 0


# ---------------------------------------------------------------------------
# 原子 / 图
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Atom:
    """一个原子。H 也是原子，不是计数。

    ★ isotope / chiral 两个字段（2026-11-29 第四轮审计 R10/R12）：
      原实现没有它们，导致往返时**静默丢失**：
        [13CH4] → [CH4]（同位素丢了，且与普通甲烷 signature 相同）
        [C@H](F)(Cl)Br → 手性中心消失
      实测 350 benchmark 有 30% 的分子带立体化学，
      评测时会把「构型翻转的产物」误判为「相同」。
    """

    elem: str
    charge: int = 0
    radicals: int = 0
    n_h: int = 0          # 隐式 H 数（显式 H 是独立原子，不在此计）
    map_id: int = 0       # 原子映射号，0 = 无
    isotope: int = 0      # 同位素质量数，0 = 未标记
    chiral: int = 0       # RDKit ChiralType 的整数值，0 = 未指定


@dataclass
class Graph:
    atoms: Dict[str, Atom] = field(default_factory=dict)
    bonds: Dict[BondKey, int] = field(default_factory=dict)
    # 键的立体标记（顺反）：{pair: RDKit BondStereo 的整数值}
    # 空表示没有立体信息。单独一个 dict 是因为 bonds 的 value 已是键级。
    stereo_bonds: Dict[BondKey, int] = field(default_factory=dict)
    # 顺反的参考原子：{pair: (key_i, key_j)}。
    # ★ 只设 SetStereo 不够，RDKit 还需要参考原子才能输出 E/Z（第四轮 R10）。
    stereo_atoms: Dict[BondKey, Tuple[str, str]] = field(default_factory=dict)
    # 键方向标记：{有向 pair: RDKit BondDir 的整数值}
    # ★ 三个关键点（第四轮 R10 实测）：
    #   1. RDKit 输出 SMILES 斜线靠 BondDir，不是双键的 stereo 标记
    #   2. BondDir 是**有向**的（相对键的 begin→end），
    #      所以 key 不能排序，且 AddBond 必须按这个方向加
    #   3. 必须在 SanitizeMol **之后**设置，之前设会被清掉
    #   不参与 signature——它只是渲染细节。
    bond_dirs: Dict[BondKey, int] = field(default_factory=dict)

    def __post_init__(self):
        # ★ 构造时立即规范化键序（2026-11-29 审计 S17）：
        #   否则 Graph({"a":...}, {("b","a"): 1}) 与 {("a","b"): 1}
        #   会被 signature 判为不同，导致去重失效。
        #   以前只有 canonical() 才会排序，靠调用方自觉——不可靠。
        if self.bonds:
            self.bonds = {tuple(sorted(k)): v for k, v in self.bonds.items()}
        if self.stereo_bonds:
            self.stereo_bonds = {tuple(sorted(k)): v
                                 for k, v in self.stereo_bonds.items()}
        if self.stereo_atoms:
            self.stereo_atoms = {tuple(sorted(k)): v
                                 for k, v in self.stereo_atoms.items()}
        # ★ bond_dirs 不排序：它是有向的（相对键 begin→end）


    # -- 规范化 ------------------------------------------------------------
    def canonical(self) -> "Graph":
        """键两端排序，保证比较稳定（__post_init__ 已做，此方法保留兼容）。

        ★ 必须传全所有字段（第四轮 R10）：漏传 stereo_atoms 会让
          canonical() 之后的顺反信息丢失，而 from_rdkit 最后就调了它。
        """
        return Graph(
            atoms=dict(self.atoms),
            bonds={tuple(sorted(k)): v for k, v in self.bonds.items()},
            stereo_bonds={tuple(sorted(k)): v
                          for k, v in self.stereo_bonds.items()},
            stereo_atoms={tuple(sorted(k)): v
                          for k, v in self.stereo_atoms.items()},
            # bond_dirs 保持有向，不排序
            bond_dirs=dict(self.bond_dirs),
        )

    def signature(self) -> str:
        """用于去重的稳定签名（不用 SMILES，避免芳香/互变异构歧义）。

        包含：原子全部化学字段 + 键级 + 键立体（E/Z）
        不包含：bond_dirs / stereo_atoms（渲染细节，非化学语义）

        ★ 只统计**真实存在的键**上的立体标记（第十轮 K2）：
          若图里混入 `stereo_bonds={("nope1","nope2"): 3}` 这类幽灵标记，
          signature 不该被它污染——signature 描述的是分子的化学身份，
          幽灵标记是坏数据，应由 check_stereo_fields 报错，而不是影响去重。
        """
        a = sorted(
            (k, v.elem, v.charge, v.radicals, v.n_h, v.isotope, v.chiral)
            for k, v in self.atoms.items()
        )
        b = sorted((k[0], k[1], o) for k, o in self.bonds.items())
        c = sorted((k[0], k[1], s) for k, s in self.stereo_bonds.items()
                   if k in self.bonds)
        return repr((a, b, c))

    def neighbors(self, key: str) -> List[str]:
        out = []
        for (i, j) in self.bonds:
            if i == key:
                out.append(j)
            elif j == key:
                out.append(i)
        return out

    def bond_sum(self, key: str) -> int:
        """该原子的键级和（用于判价态）。"""
        return sum(o for (i, j), o in self.bonds.items() if i == key or j == key)

    def copy(self) -> "Graph":
        """深一层复制（Atom 是 frozen，可直接共享）。

        ★ 必须复制**所有**字段（2026-11-29 第五轮审计 V11）：
          原实现只传 atoms/bonds，导致 copy 之后立体信息全部丢失。
          而 `apply()` 第一步就是 `g.copy()`——于是**经过 apply 的每一步
          立体化学都会消失**，上一轮的立体修复等于只在直通时有效。
        """
        return Graph(
            atoms=dict(self.atoms),
            bonds=dict(self.bonds),
            stereo_bonds=dict(self.stereo_bonds),
            stereo_atoms=dict(self.stereo_atoms),
            bond_dirs=dict(self.bond_dirs),
        )


# ---------------------------------------------------------------------------
# RDKit <-> Graph
# ---------------------------------------------------------------------------
def _kekulize_copy(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """返回 Kekulé 化的副本；失败返回 None（键级必须是 1/2/3）。"""
    m = Chem.Mol(mol)
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
        return m
    except Exception:
        return None


def _ensure_full_mapping(mol: Chem.Mol, start: int = 1) -> Chem.Mol:
    """给所有无 map 的原子补一个不冲突的 map 号（从 start 起递增）。"""
    m = Chem.Mol(mol)
    used = {a.GetAtomMapNum() for a in m.GetAtoms() if a.GetAtomMapNum()}
    nxt = max(max(used) + 1 if used else 1, start)
    for a in m.GetAtoms():
        if not a.GetAtomMapNum():
            while nxt in used:
                nxt += 1
            a.SetAtomMapNum(nxt)
            used.add(nxt)
            nxt += 1
    return m


def align_by_topology(rmol: Chem.Mol, pmol: Chem.Mol) -> Optional[Chem.Mol]:
    """对无 map 的原子，按「最大公共子结构」把 P 的原子对应到 R 的 map。

    ★ 为什么需要（2026-11-29 实测）：
      PMechDB 的原子映射极不完整 —— 反应物有 map 的原子占比 mean 25.0%、
      median 20.8%，全映射只有 86/12789 条。
      只在「已映射子图」上做 Δ，重建率 100%（12789/12789）；
      但若把未映射原子按索引当键，重建率掉到 15.22%。

    做法：用 RDKit 的 GetSubstructMatch（两边都先去掉 H、清 map），
    把 R 的 map 号抄给 P 中对应的原子。失败返回 None。

    注意：这一步是权宜之计。正确做法是数据集本身带完整映射
    （FlowER 就是 100% 映射）。PMechDB 缺映射，只能事后对齐。
    """
    r = Chem.Mol(rmol)
    p = Chem.Mol(pmol)
    rn = Chem.RemoveHs(Chem.RWMol(r))
    pn = Chem.RemoveHs(Chem.RWMol(p))

    # 清掉 pn 的 map，避免干扰匹配
    for a in pn.GetAtoms():
        a.SetAtomMapNum(0)

    try:
        # 用 R 的去 map 版本做查询
        query = Chem.RWMol(rn)
        for a in query.GetAtoms():
            a.SetAtomMapNum(0)
        q = query.GetMol()
        match = pn.GetSubstructMatch(q)
        if not match:
            return None
    except Exception:
        return None

    # match[i] = pn 中对应 rn 第 i 个原子的索引
    # 把 rn 的 map 传给 pn 对应原子
    rmap_by_idx = {a.GetIdx(): a.GetAtomMapNum() for a in rn.GetAtoms()
                   if a.GetAtomMapNum()}
    p_out = Chem.RWMol(p)
    pn_to_p = {a.GetIdx(): a.GetIdx() for a in pn.GetAtoms()}
    for rn_idx, pn_idx in enumerate(match):
        if rn_idx in rmap_by_idx:
            p_out.GetAtomWithIdx(pn_idx).SetAtomMapNum(rmap_by_idx[rn_idx])
    out = p_out.GetMol()

    # 剩下的无 map 原子补号（用 R 没占用的号段）
    used_r = set(rmap_by_idx.values())
    return _ensure_full_mapping(out, start=(max(used_r) + 1) if used_r else 1)


def check_rdkit_maps(mol: Chem.Mol) -> List[str]:
    """检查 RDKit 分子的原子映射号是否有重复。

    ★ 为什么必须查（2026-11-29 对抗性自检发现）：
      from_rdkit 用 `m{map}` 作原子键。若两个原子共用同一个 map 号，
      后者会覆盖前者，**原子静默丢失且不报错**。
      实测 `[CH3:1][CH2:1][OH:3]`（3 原子）会变成 2 原子的图。

      当前真实数据（PMechDB / FlowER）没有重复 map（实测 0%），
      但手写 SMILES 时很容易犯这个错，所以必须在这里拦住。

    返回违规描述列表；空列表表示没问题。
    """
    if mol is None:
        return ["分子为 None"]
    seen: Dict[int, int] = {}
    dups: Dict[int, List[int]] = {}
    for a in mol.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        if mp in seen:
            dups.setdefault(mp, [seen[mp]]).append(a.GetIdx())
        else:
            seen[mp] = a.GetIdx()
    out = []
    for mp, idxs in dups.items():
        elems = [mol.GetAtomWithIdx(i).GetSymbol() for i in idxs]
        out.append(f"map {mp} 被 {len(idxs)} 个原子共用: "
                   f"{list(zip(idxs, elems))}")
    return out


def from_rdkit(mol: Chem.Mol, require_kekule: bool = True,
               fill_missing_maps: bool = False) -> Optional[Graph]:
    """RDKit 分子 → Graph。默认要求能 Kekulé 化。

    ⚠️ 以下情况返回 None（不静默出错）：
      - 分子为 None
      - 无法 Kekulé 化（有芳香但化不开）
      - **原子映射号重复**（否则会静默丢原子，见 check_rdkit_maps）
      - 键级不在 1/2/3 内
    """
    if mol is None:
        return None
    # ★ 先查 map 重复：不做这一步会导致原子丢失且无提示
    if check_rdkit_maps(mol):
        return None

    m = _kekulize_copy(mol)
    if m is None:
        if require_kekule:
            return None
        m = mol
    if fill_missing_maps:
        m = _ensure_full_mapping(m)

    atoms: Dict[str, Atom] = {}
    idx2key: Dict[int, str] = {}
    # ★ 无 map 原子的 key 用 canonical rank，而非创建顺序（#idx）。
    #   理由（2026-11-29 对抗性审计 S13/S17）：
    #     用 #idx 时，'CCO' 与 'OCC' 会生成不同的 key，
    #     导致同一分子被判为不同状态，搜索去重失效、重复探索。
    #   canonical rank 与 SMILES 写法无关，故稳定。
    #   有 map 的原子仍用 m{map}（map 是数据给的身份，必须保留）。
    need_rank = any(not a.GetAtomMapNum() for a in m.GetAtoms())
    ranks = (list(Chem.CanonicalRankAtoms(m, breakTies=True))
             if need_rank else [])

    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if mp:
            key = f"m{mp}"
        else:
            key = f"#r{ranks[a.GetIdx()]}" if ranks else f"#{a.GetIdx()}"
        idx2key[a.GetIdx()] = key
        sym = a.GetSymbol()
        atoms[key] = Atom(
            elem=sym,
            charge=a.GetFormalCharge(),
            radicals=a.GetNumRadicalElectrons(),
            n_h=0 if sym == "H" else a.GetTotalNumHs(includeNeighbors=False),
            map_id=mp,
            isotope=a.GetIsotope(),
            chiral=int(a.GetChiralTag()),
        )

    bonds: Dict[BondKey, int] = {}
    stereo_bonds: Dict[BondKey, int] = {}
    stereo_atoms: Dict[BondKey, Tuple[str, str]] = {}
    bond_dirs: Dict[BondKey, int] = {}
    for b in m.GetBonds():
        i = idx2key[b.GetBeginAtomIdx()]
        j = idx2key[b.GetEndAtomIdx()]
        order = int(round(b.GetBondTypeAsDouble()))
        if order not in (1, 2, 3):
            return None
        pair = tuple(sorted((i, j)))
        bonds[pair] = order
        # 键方向（SMILES 斜线的来源）——保存为**有向**的 (begin, end)
        bd = int(b.GetBondDir())
        if bd:
            bond_dirs[(i, j)] = bd
        # 顺反等键立体标记（0 = STEREONONE）
        st = int(b.GetStereo())
        if st != 0:
            stereo_bonds[pair] = st
            # ★ 同时保存参考原子，否则 to_rdkit 时无法输出 E/Z（第四轮 R10）
            try:
                sa = b.GetStereoAtoms()
                if len(sa) == 2:
                    a1 = idx2key.get(sa[0])
                    a2 = idx2key.get(sa[1])
                    if a1 and a2:
                        stereo_atoms[pair] = (a1, a2)
            except Exception:
                pass

    return Graph(atoms, bonds, stereo_bonds, stereo_atoms,
                 bond_dirs).canonical()


# _PS_NOH 不在模块级定义：首次访问经 __getattr__ 懒加载（removeHs=False 在那里设）


def atoms_on_rings(g: Graph) -> set:
    """返回位于环上的原子 key 集合（图论剪枝法，不依赖 RDKit）。

    做法：反复删除度为 1 的原子，剩下的必然都在环上。
    对每个连通分量独立有效（森林会被全部剪掉）。
    """
    adj: Dict[str, List[str]] = {k: [] for k in g.atoms}
    degree: Dict[str, int] = {k: 0 for k in g.atoms}
    for (i, j) in g.bonds:
        if i in adj and j in adj:
            adj[i].append(j)
            adj[j].append(i)
            degree[i] += 1
            degree[j] += 1

    removed = set()
    stack = [k for k, d in degree.items() if d <= 1]
    while stack:
        k = stack.pop()
        if k in removed:
            continue
        removed.add(k)
        for nb in adj[k]:
            if nb not in removed:
                degree[nb] -= 1
                if degree[nb] <= 1:
                    stack.append(nb)
    return set(g.atoms) - removed


def resonance_equivalent(a: Graph, b: Graph) -> Tuple[bool, str]:
    """判断 b 是否只是 a 的「另一种共振式 / 电荷表示」。

    ## 背景（2026-11-30，用户拍板）

    FlowER 的相邻两步之间，同一个分子有时会换一种表示：
    电荷在环内迁移 + 环内单双键重排（总电荷不变、无原子增减）。
    化学上这是同一分子的不同共振式，**不是一步反应**。

    实测占相邻步差异的 1.68%。用户决定：**当连续处理，不计 Δ**。

    ## 判定条件（保守，只认环内共振）

    1. 原子集合完全相同
    2. 键集合完全相同（无增删）
    3. 逐原子元素相同
    4. 总电荷相同（只是位置变）
    5. 原子变化只有 charge（radicals/n_h/chiral/isotope 都不变）
    6. 键级变化 |Δ| 恰好 = 1
    7. 所有变化的键，两端都在环上

    条件 7 是关键——把「链上的互变异构/共轭」排除在外，
    只处理明确的环内共振，避免误合并真实反应。

    ## ★ 返回值语义（重要，容易被误用）

    返回 `(True, 原因)` 表示「b 是 a 的另一种共振式写法」。

    **`(False, "完全相同")` 不表示"不同"** —— 它表示两个图**一模一样**，
    连共振差异都没有。此时调用方应当已经因为 `signature()` 相等而
    判为「连续」，根本不该走到这里。

    实测两个调用点（`flower.parse_chain` / `diagnose_continuity.classify`）
    都在 `signature()` 不相等的分支里调用，所以这个情况不会出现。
    但如果你要在别处用，**必须先自己判 signature**，
    否则会把"完全相同的两个图"误判为不连续。

    Returns:
        (是否等价, 原因说明)
    """
    if set(a.atoms) != set(b.atoms):
        return False, "原子集合不同"
    if set(a.bonds) != set(b.bonds):
        return False, "键集合不同（有增删）"

    for k in a.atoms:
        x, y = a.atoms[k], b.atoms[k]
        if x.elem != y.elem:
            return False, "元素不同"
        if x.radicals != y.radicals:
            return False, "自由基不同"
        if x.n_h != y.n_h:
            return False, "n_h 不同"
        if x.chiral != y.chiral:
            return False, "手性不同"
        if x.isotope != y.isotope:
            return False, "同位素不同"

    if total_charge(a) != total_charge(b):
        return False, "总电荷不同"

    changed_bonds = [k for k in a.bonds if a.bonds[k] != b.bonds.get(k, 0)]
    if not changed_bonds:
        # 只有电荷变化、没有键级变化
        if any(a.atoms[k].charge != b.atoms[k].charge for k in a.atoms):
            return True, "仅电荷迁移（无键级变化）"
        # ★ 两个图完全一样：见上面「返回值语义」。
        #   调用方本应已判 signature 相等，这里是防御性返回。
        return False, "完全相同（调用方应先判 signature）"

    for pair in changed_bonds:
        da = abs(a.bonds[pair] - b.bonds[pair])
        if da != 1:
            return False, f"键级变化不是 ±1：{pair}"

    ring = atoms_on_rings(a)
    for (i, j) in changed_bonds:
        if i not in ring or j not in ring:
            return False, f"变化的键不在环内：{i}-{j}"

    return True, f"环内共振（{len(changed_bonds)} 个键级互换）"


def kekule_normalize(g: Graph) -> Graph:
    """把分子归一化到**唯一的 Kekulé 式**。

    ## 为什么必须有（2026-11-30，用户指出）

    同一个芳香分子用不同 SMILES 写法解析，RDKit 的 Kekulize 会选出
    **不同的单双键分配**。实测苯酚的 4 种写法产生 3 种分配：

        c1ccccc1O     → [1,2,1,2,1,1,2]
        Oc1ccccc1     → [1,2,1,2,1,2,1]
        c1cc(O)ccc1   → [1,2,1,1,2,1,2]
        OC1=CC=CC=C1  → [1,2,1,2,1,2,1]

    结果：相邻两步的同一个芳香环若换了画法，Δ 里就会出现 4–8 处
    「单双键互换」——**这在化学上是同一个分子，纯属噪声**。
    实测这类（ring_kekule）占相邻步断裂的 1.7%。

    ## 方法

    转 RDKit → Kekulize → 取规范 Kekulé SMILES → 再解析回 Graph。
    实测对苯酚/二甲苯/吡啶/咪唑/萘/吲哚，各种写法都归一到同一结果。

    ## 代价

    每个分子约 0.2 ms（含一次 SMILES 往返）。全量 386 万个分子约 13 分钟，
    但能显著减小 Δ 规模、提升训练数据质量。

    若归一化导致化学身份改变（signature 变了），**退回原图**——宁可保留
    原始 Kekulé，也不要引入错误的化学。
    """
    # 快速路径：无环分子不可能是芳香环，直接返回
    if not g.bonds:
        return g
    m = to_rdkit(g)
    if m is None:
        return g
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
        smi = Chem.MolToSmiles(m, kekuleSmiles=True, isomericSmiles=True)
    except Exception:
        return g
    if not smi:
        return g
    m2 = Chem.MolFromSmiles(smi, _PS_NOH)
    if m2 is None:
        return g
    g2 = from_rdkit(m2)
    if g2 is None:
        return g
    # ★ 只接受「化学上相同」的归一化结果
    if g2.signature() != g.signature():
        return g
    return g2


def to_rdkit(g: Graph) -> Optional[Chem.Mol]:
    """Graph → RDKit 分子。键级非法时返回 None（不抛异常）。"""
    # ★ 先查键级：1.5 等非法值会让 BT 字典查找直接 KeyError，
    #   而「抛异常」比「返回 None」更难被调用方统一处理
    for (i, j), order in g.bonds.items():
        if order not in (1, 2, 3):
            return None
        if i not in g.atoms or j not in g.atoms or i == j:
            return None

    rw = Chem.RWMol()
    key2idx: Dict[str, int] = {}
    for key, a in g.atoms.items():
        at = Chem.Atom(a.elem)
        at.SetFormalCharge(a.charge)
        at.SetNumRadicalElectrons(a.radicals)
        if a.isotope:
            at.SetIsotope(a.isotope)
        if a.elem != "H":
            at.SetNoImplicit(True)
            at.SetNumExplicitHs(a.n_h)
        if a.map_id:
            at.SetAtomMapNum(a.map_id)
        if a.chiral:
            at.SetChiralTag(Chem.ChiralType(a.chiral))
        key2idx[key] = rw.AddAtom(at)

    BT = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (i, j), order in g.bonds.items():
        if i not in key2idx or j not in key2idx:
            return None
        # ★ 按 bond_dirs 记录的方向加键（第四轮 R10）：
        #   BondDir 是有向的，加键时 begin/end 反了会导致 E/Z 变反。
        #   实测：C/C=C/C 曾被恢复成 C/C=C\C。
        if (i, j) in g.bond_dirs:
            bi, bj = i, j
        elif (j, i) in g.bond_dirs:
            bi, bj = j, i
        else:
            bi, bj = i, j
        rw.AddBond(key2idx[bi], key2idx[bj], BT[order])

    m = rw.GetMol()
    # ★ 必须先 Sanitize 再设立体/方向（第四轮 R10）：
    #   SanitizeMol 会清掉 Sanitize 之前设的 BondDir，
    #   实测「Sanitize 前设」→ 输出 CC=CC（斜线丢失），
    #   「Sanitize 后设」→ 正确输出 C/C=C/C。
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m)
    except Exception:
        return None

    # 恢复键方向（SMILES 斜线的来源）
    # ★ 优先用图上已有的 dir；若缺失，则由 RDKit 从 stereo 现算（第九轮 J8/J9）
    #
    # ★ 不再静默吞异常（2026-11-30 审计）：
    #   原实现三处 `except Exception: pass` 意味着「立体信息恢复失败 → 当作没有」，
    #   出来的分子看着正常、实际丢了 E/Z。FlowER 数据全无立体，所以一直没暴露；
    #   但 350 benchmark 有 30% 带立体，到那时才会发现而且极难定位。
    #   改为：记录到模块级计数器 + 发警告。不直接 raise，因为立体是渲染/校验信息，
    #   不该让一个分子因此整体转换失败（那会把问题升级成「解析失败」而更隐蔽）。
    global _STEREO_RESTORE_FAILS
    dirs = dict(g.bond_dirs)
    for (i, j), bd in dirs.items():
        if i not in key2idx or j not in key2idx:
            continue
        try:
            m.GetBondBetweenAtoms(key2idx[i], key2idx[j]).SetBondDir(
                Chem.BondDir(bd))
        except Exception as e:
            _STEREO_RESTORE_FAILS += 1
            warnings.warn(
                f"恢复键方向失败（{i}-{j}, dir={bd}）：{e}",
                RuntimeWarning, stacklevel=2)

    # 恢复键立体标记（顺反）
    for (i, j), st in g.stereo_bonds.items():
        if i not in key2idx or j not in key2idx:
            continue
        try:
            bond = m.GetBondBetweenAtoms(key2idx[i], key2idx[j])
            bond.SetStereo(Chem.BondStereo(st))
            sa = g.stereo_atoms.get(tuple(sorted((i, j))))
            if sa and sa[0] in key2idx and sa[1] in key2idx:
                bond.SetStereoAtoms(key2idx[sa[0]], key2idx[sa[1]])
        except Exception as e:
            _STEREO_RESTORE_FAILS += 1
            warnings.warn(
                f"恢复键立体失败（{i}-{j}, stereo={st}）：{e}",
                RuntimeWarning, stacklevel=2)

    # ★ 无 dir 但有 stereo 时，让 RDKit 自己算方向（不手写规则，避免符号搞反）
    if g.stereo_bonds and not dirs:
        try:
            Chem.SetDoubleBondNeighborDirections(m)
        except Exception as e:
            _STEREO_RESTORE_FAILS += 1
            warnings.warn(
                f"自动计算键方向失败：{e}", RuntimeWarning, stacklevel=2)
    return m


def graph_smiles(g: Graph) -> Optional[str]:
    m = to_rdkit(g)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Δ（差量）
# ---------------------------------------------------------------------------
@dataclass
class Delta:
    """一步内全部变化。传「新值」而非「增量」，避免语义歧义。

    ## 字段说明

    | 字段 | 内容 | 含义 |
    |---|---|---|
    | `atom_changes` | (key, charge, radicals, n_h) | 原子的电荷/自由基/H 数 |
    | `bond_changes` | (i, j, order) | 键级；order=0 删键 |
    | `added_atoms` / `removed_atoms` | — | 原子增删 |
    | `chiral_changes` | (key, chiral) | **手性标记**（RDKit ChiralType）|
    | `isotope_changes` | (key, isotope) | **同位素质量数** |
    | `stereo_changes` | (i, j, stereo) | **键立体**（E/Z）；stereo=0 清除 |
    | `dir_changes` | (i, j, dir) | **键方向**（有向，i→j）；dir=0 清除 |

    ## 后四个字段是 2026-11-30 第八轮审计后补的

    原本 Δ 只能表达 charge/radicals/n_h，导致：
      - SN2 手性翻转 `[C@H]` → `[C@@H]` → Δ 为空，无法表达
      - 顺反翻转 `C/C=C/C` → `C/C=C\\C` → Δ 为空
      - 同位素标记 `[CH4]` → `[13CH4]` → Δ 为空

    实测 350 benchmark 有 30% 分子带立体化学，评测时会全部丢失。

    `dir_changes` 单独存在的理由：RDKit 输出 SMILES 斜线靠的是
    **键方向**（BondDir），不是 stereo 标记；两者的翻转是独立的。
    """

    atom_changes: List[Tuple[str, int, int, int]] = field(default_factory=list)
    # (key, new_charge, new_radicals, new_n_h)

    bond_changes: List[Tuple[str, str, int]] = field(default_factory=list)
    # (key_i, key_j, new_order)；new_order = 0 表示删键

    added_atoms: Dict[str, Atom] = field(default_factory=dict)
    removed_atoms: List[str] = field(default_factory=list)

    # -- 立体与同位素（第八轮审计补）--------------------------------------
    chiral_changes: List[Tuple[str, int]] = field(default_factory=list)
    # (key, new_chiral)

    isotope_changes: List[Tuple[str, int]] = field(default_factory=list)
    # (key, new_isotope)

    stereo_changes: List[Tuple[str, str, int]] = field(default_factory=list)
    # (i, j, new_stereo)；new_stereo = 0 表示清除该键的立体标记

    dir_changes: List[Tuple[str, str, int]] = field(default_factory=list)
    # (i, j, new_dir)；**有向**（i→j）；new_dir = 0 表示清除

    def is_empty(self) -> bool:
        return not (self.atom_changes or self.bond_changes
                    or self.added_atoms or self.removed_atoms
                    or self.chiral_changes or self.isotope_changes
                    or self.stereo_changes or self.dir_changes)

    def size(self) -> Tuple[int, int]:
        """(原子改变数, 键改变数)。立体/同位素变化不计入。"""
        return len(self.atom_changes), len(self.bond_changes)

    def stereo_size(self) -> int:
        """立体与同位素变化的条数（用于诊断）。"""
        return (len(self.chiral_changes) + len(self.isotope_changes)
                + len(self.stereo_changes) + len(self.dir_changes))


def clear_bond_stereo(g: Graph, i: str, j: str,
                      also_neighbors: bool = True) -> None:
    """清除某根键的立体标记（就地修改）。

    ★ 为什么必须有这个（2026-11-29 第六轮审计 G1）：
      键级一旦变化，原来的顺反标记就无意义了：
        - 双键降单键：不再是立体中心
        - 单键升双键：原来的方向标记不再对应
      如果不清，会留下**幽灵标记**：signature 里带着已失效的立体信息，
      导致去重失效；更糟的是之后若键级变回来，旧标记会「复活」而可能是错的。

    also_neighbors=True 时连带清除相邻键的 bond_dirs：
      因为 RDKit 的斜线标记取决于相邻单键的方向，
      双键消失后那些方向标记也失去意义。
    """
    pair = tuple(sorted((i, j)))
    g.stereo_bonds.pop(pair, None)
    g.stereo_atoms.pop(pair, None)
    g.bond_dirs.pop((i, j), None)
    g.bond_dirs.pop((j, i), None)
    if also_neighbors:
        for k in list(g.bond_dirs):
            a, b = k[0], k[1]
            if a == i or a == j or b == i or b == j:
                g.bond_dirs.pop(k, None)


def set_bond_order(g: Graph, i: str, j: str, order: int) -> bool:
    """设置键级并同步维护立体标记（就地修改）。order=0 表示删键。

    这是**唯一**应该被用来改键级的入口——
    apply() 与 executor 的所有基本动作都走它，保证立体标记不会残留。
    """
    if i == j or i not in g.atoms or j not in g.atoms:
        return False
    pair = tuple(sorted((i, j)))
    old = g.bonds.get(pair, 0)
    if order == 0:
        g.bonds.pop(pair, None)
        if old != 0:
            clear_bond_stereo(g, i, j)
        # 删键后相邻键的方向标记也失效
        clear_bond_stereo(g, i, j)
        for k in list(g.bond_dirs):
            if i in k or j in k:
                g.bond_dirs.pop(k, None)
        return True
    if order not in (1, 2, 3):
        return False
    g.bonds[pair] = order
    if old != order:
        # 键级变了 → 原来的立体信息作废
        clear_bond_stereo(g, i, j)
    return True


class ElementMismatchError(ValueError):
    """同一个 map 号在两图里元素不同。

    Chemistry 上元素不会凭空改变（除核反应），出现这种情况几乎总是
    **上游 map 号错误**。Delta 无法表达元素变化，所以必须显式报错，
    不能静默跳过——否则会产出 4 配位氢这类荒谬结构。
    """


def diff(a: Graph, b: Graph) -> Delta:
    """从 a 到 b 的差量。

    ★ 任一为 None 时**抛 ValueError**，而不是返回空 Delta。
      理由：返回空 Delta 会静默地变成「没有变化」，
      与「两个相同分子」无法区分，会把上游 bug 藏起来。
    """
    if a is None or b is None:
        raise ValueError(
            f"diff() 收到 None（a={a is None}, b={b is None}）——"
            f"通常说明 from_rdkit() 失败但调用方没检查返回值")
    d = Delta()
    # ★ 排序保证输出确定（2026-11-30）：
    #   set 的迭代顺序受 str hash 随机化（PYTHONHASHSEED）影响，
    #   导致同一份输入在不同进程/不同运行产出**不同的字节**。
    #   实测：并行版与单进程版 2626/2696 条记录的 delta 顺序不同，
    #   而内容完全一致——这是不可复现的严重问题（数据版本无法比对、
    #   缓存 fingerprint 失效、diff 无法用于回归测试）。
    common = sorted(set(a.atoms) & set(b.atoms))

    for k in common:
        x, y = a.atoms[k], b.atoms[k]
        # ★ 元素变化必须报错（2026-11-30 发现的实际 bug）：
        #   Delta 的 atom_changes 只承载 (charge, radicals, n_h)，
        #   **无法表达元素改变**。若静默忽略，「H 变成 C」会留下一个 H 原子
        #   却带着 C 的键连数，产生 4 配位氢这种荒谬结构。
        #   实测来源：FlowER 的 map 号在链内不一致
        #   （val 0.07%、test 0.13% 的链，典型 RXNMapper 映射错误）。
        if x.elem != y.elem:
            raise ElementMismatchError(
                f"原子 {k} 的元素从 {x.elem} 变成 {y.elem}——"
                f"Delta 无法表达元素变化，通常说明 map 号在两步之间不一致")
        if (x.charge, x.radicals, x.n_h) != (y.charge, y.radicals, y.n_h):
            d.atom_changes.append((k, y.charge, y.radicals, y.n_h))
        # ★ 立体与同位素（第八轮审计）：
        #   原来只比 charge/radicals/n_h，导致手性翻转、同位素标记的 Δ 为空。
        if x.chiral != y.chiral:
            d.chiral_changes.append((k, y.chiral))
        if x.isotope != y.isotope:
            d.isotope_changes.append((k, y.isotope))

    for k in sorted(set(b.atoms) - set(a.atoms)):
        d.added_atoms[k] = b.atoms[k]
    for k in sorted(set(a.atoms) - set(b.atoms)):
        d.removed_atoms.append(k)

    for pair in sorted(set(a.bonds) | set(b.bonds)):
        oa = a.bonds.get(pair, 0)
        ob = b.bonds.get(pair, 0)
        if oa != ob:
            d.bond_changes.append((pair[0], pair[1], ob))
    # 键立体（E/Z）——这是**化学语义**，必须记录
    for pair in sorted(set(a.bonds) | set(b.bonds)):
        sa = a.stereo_bonds.get(pair, 0)
        sb = b.stereo_bonds.get(pair, 0)
        if sa != sb:
            d.stereo_changes.append((pair[0], pair[1], sb))

    # ★ 键方向**不记录**（2026-11-30 第九轮 J8/J9）：
    #   BondDir 是 SMILES 写法的副产物，不是化学语义。
    #   实测 `C/C=C/C` 与 `C\C=C\C` 是同一分子（signature 相同），
    #   但 bond_dirs 里一个是 4/4、另一个是 3/3。
    #   若把 dir 记进 Δ，就会出现「signature 说相同、diff 说有变化」的矛盾，
    #   搜索层用 diff.is_empty() 判断「是否到达目标」时会误判。
    #
    #   正确做法：dir 作为渲染缓存。to_rdkit 时用
    #   Chem.SetDoubleBondNeighborDirections() 从 stereo 现算。
    return d


def apply(g: Graph, d: Delta) -> Optional[Graph]:
    """把 Δ 应用到图。返回新图；若引用了不存在的原子则返回 None。

    ⚠️ 只做机械应用，不做化学校验。
       需要「可信的状态转移」请用 apply_checked()。

    ★ 重复的 bond_changes / atom_changes 会返回 None（2026-11-29 审计 S14 / V6b）：
      同一根键给两个不同值、或同一原子给两个不同状态时，若静默「后写覆盖」，
      会掩盖上游构造 Δ 时的 bug。必须先检查再应用。
    """
    # 检查 bond_changes 是否有重复的键
    seen_pairs = set()
    for (i, j, order) in d.bond_changes:
        pair = tuple(sorted((i, j)))
        if pair in seen_pairs:
            return None
        seen_pairs.add(pair)

    # ★ 检查 atom_changes 是否有重复的原子（第五轮 V6b）
    seen_atoms = set()
    for (k, chg, rad, nh) in d.atom_changes:
        if k in seen_atoms:
            return None
        seen_atoms.add(k)

    # ★ 检查新四类字段的重复（同 key 给两个值会静默覆盖）
    #   （2026-11-30 第九轮 J1）
    #   注意 dir_changes 是**有向**的，(i,j) 与 (j,i) 是同一根键，
    #   重复检测必须按无序 pair，否则「同一根键给两个方向」会漏检。
    for lst, name in ((d.chiral_changes, "chiral_changes"),
                      (d.isotope_changes, "isotope_changes"),
                      (d.stereo_changes, "stereo_changes"),
                      (d.dir_changes, "dir_changes")):
        seen = set()
        for item in lst:
            if name in ("chiral_changes", "isotope_changes"):
                key = item[0]
            else:
                # stereo/dir 都是键级字段，按无序对去重
                key = tuple(sorted(item[:2]))
            if key in seen:
                return None
            seen.add(key)

    out = g.copy()

    for k in d.removed_atoms:
        if k not in out.atoms:
            return None
        del out.atoms[k]
        # ★ 删原子时必须同步清理所有以它为端点的记录（第五轮 V11 同类）：
        #   原来只清 bonds，留下 stereo_bonds / bond_dirs 引用已删原子，
        #   后续 to_rdkit 会静默跳过（不报错），或在 signature 里留下幽灵键。
        out.bonds = {p: o for p, o in out.bonds.items() if k not in p}
        out.stereo_bonds = {p: v for p, v in out.stereo_bonds.items()
                            if k not in p}
        out.stereo_atoms = {p: v for p, v in out.stereo_atoms.items()
                            if k not in p}
        out.bond_dirs = {p: v for p, v in out.bond_dirs.items() if k not in p}

    for k, atom in d.added_atoms.items():
        if k in out.atoms:
            return None
        out.atoms[k] = atom

    for (k, chg, rad, nh) in d.atom_changes:
        if k not in out.atoms:
            return None
        old = out.atoms[k]
        # ★ 保留 isotope / chiral（第四轮审计 R10/R12）：
        #   原实现写死 Atom(old.elem, chg, rad, nh, old.map_id)，
        #   会把同位素与手性信息静默丢掉。
        out.atoms[k] = Atom(old.elem, chg, rad, nh, old.map_id,
                            old.isotope, old.chiral)

    for (i, j, order) in d.bond_changes:
        if i not in out.atoms or j not in out.atoms or i == j:
            return None
        # ★ 统一走 set_bond_order，它会同步清理立体标记（第六轮 G1）
        if not set_bond_order(out, i, j, order):
            return None

    # ---- 立体与同位素（第八轮补，第九轮加固）----------------------------
    # 顺序很重要：先设 chiral/isotope，再设 stereo/dir。
    # 因为 bond_changes 可能刚清掉立体标记，这里是在其上重新指定。
    #
    # ★ 第九轮的三个加固：
    #   J2 键必须存在且键级 ≥ 2（stereo 只对多重键有意义，单键设 E/Z 无意义）
    #   J4 数值必须在 RDKit 枚举的合法范围内
    for (k, new_chiral) in d.chiral_changes:
        if k not in out.atoms:
            return None
        if not (0 <= new_chiral <= 8):        # RDKit ChiralType 0..8
            return None
        old = out.atoms[k]
        out.atoms[k] = Atom(old.elem, old.charge, old.radicals, old.n_h,
                            old.map_id, old.isotope, new_chiral)

    for (k, new_iso) in d.isotope_changes:
        if k not in out.atoms:
            return None
        if not (0 <= new_iso <= 300):         # 质量数上界留余量
            return None
        old = out.atoms[k]
        out.atoms[k] = Atom(old.elem, old.charge, old.radicals, old.n_h,
                            old.map_id, new_iso, old.chiral)

    for (i, j, new_stereo) in d.stereo_changes:
        if i not in out.atoms or j not in out.atoms:
            return None
        pair = tuple(sorted((i, j)))
        # ★ J2：键必须还在（可能刚被 bond_changes 删掉）
        if pair not in out.bonds:
            return None
        if new_stereo == 0:
            out.stereo_bonds.pop(pair, None)
            out.stereo_atoms.pop(pair, None)
            # ★ 顺带清掉相关 dir，避免旧方向残留导致输出反了（第九轮 J8）
            for k in list(out.bond_dirs):
                if i in k or j in k:
                    out.bond_dirs.pop(k, None)
        else:
            if not (0 <= new_stereo <= 7):    # RDKit BondStereo 0..7
                return None
            # ★ J3+J5：E/Z 只对**双键**有意义
            #   单键：没有构型；三键：线性，没有 E/Z
            if out.bonds[pair] != 2:
                return None
            out.stereo_bonds[pair] = new_stereo
            # 参考原子：取双键两端各自的邻居（RDKit 要求）
            na = [k for k in out.neighbors(i) if k != j]
            nb = [k for k in out.neighbors(j) if k != i]
            if na and nb:
                out.stereo_atoms[pair] = (na[0], nb[0])
            # ★ 旧方向必须清掉：否则 to_rdkit 会用旧 dir 输出错误的 E/Z
            for k in list(out.bond_dirs):
                if i in k or j in k:
                    out.bond_dirs.pop(k, None)

    for (i, j, new_dir) in d.dir_changes:
        if i not in out.atoms or j not in out.atoms:
            return None
        pair = tuple(sorted((i, j)))
        # ★ J2：键必须还在
        if pair not in out.bonds:
            return None
        if new_dir == 0:
            out.bond_dirs.pop((i, j), None)
            out.bond_dirs.pop((j, i), None)
        else:
            if not (0 <= new_dir <= 6):       # RDKit BondDir 0..6
                return None
            # 有向：先清掉两个方向，再按给定方向写
            out.bond_dirs.pop((j, i), None)
            out.bond_dirs[(i, j)] = new_dir

    return out.canonical()


# ---------------------------------------------------------------------------
# 带校验的状态转移（搜索层真正用的东西）
# ---------------------------------------------------------------------------
def apply_checked(g: Graph, d: Delta, strict_valence: bool = True
                  ) -> Tuple[Optional[Graph], List[str]]:
    """应用 Δ 并做硬校验。返回 (新图, 问题列表)；有问题时新图为 None。

    ## 为什么需要这个

    搜索层每一步都调用「状态 + Δ → 下一状态」。如果这一步静默接受非法 Δ，
    就会产生化学上不存在的中间体，污染整条搜索路径，而且**不报错**。

    ## 校验项（硬约束）

    1. **引用完整**：Δ 引用的原子/键必须存在
    2. **键级合法**：只能是 1 / 2 / 3（0 = 删键），不允许 1.5
    3. **元素守恒**：Δ 不能让原子凭空消失或出现
    4. **电荷守恒**：总电荷必须不变
    5. **价态合法**：结果中不允许出现**新增**的价态违规

    ## 第 5 条的细节（重要）

    不能简单地对结果跑 check_valence 然后拒绝——因为**输入本身可能就违规**
    （例如 FlowER 里 9% 的分子含磷叶立德这类非常规价态）。
    那样会把「数据本来如此」误判成「Δ 的错」。

    正确做法：比较**应用前后**的违规集合，只报新增的。
    """
    problems: List[str] = []

    # 0：输入图本身必须合法（键级、自环、悬空键）
    #    否则后续所有检查都建立在非法输入上
    input_bad = check_bond_orders(g)
    if input_bad:
        problems.append("输入图非法: " + "; ".join(input_bad))
        return None, problems

    # 0b：原子字段也必须合法（H 的 n_h、负值、极端电荷/自由基）
    #     否则 element_tally 与 check_valence 都会被绕过
    field_bad = check_atom_fields(g)
    if field_bad:
        problems.append("输入图原子字段非法: " + "; ".join(field_bad))
        return None, problems

    # 0c：立体字段的引用完整性（第九轮 K7）
    #     否则幽灵标记会污染 signature，而所有其他检查都察觉不到
    stereo_bad = check_stereo_fields(g)
    if stereo_bad:
        problems.append("输入图立体字段非法: " + "; ".join(stereo_bad))
        return None, problems

    # 1 + 2：机械应用（apply 已内含引用完整与键级检查）
    out = apply(g, d)
    if out is None:
        problems.append("引用完整或键级不合法：Δ 引用了不存在的原子/键，"
                        "或给出了 1/2/3 以外的键级，或对同一根键给了多次修改")
        return None, problems

    # 3：元素守恒
    tb, ta = element_tally(g), element_tally(out)
    if tb != ta:
        keys = set(tb) | set(ta)
        diff_desc = ", ".join(f"{k} {tb.get(k, 0)}→{ta.get(k, 0)}"
                              for k in sorted(keys) if tb.get(k, 0) != ta.get(k, 0))
        # ★ 定位到具体的 Δ 条目，否则错误信息无法用来排查
        culprits = []
        for (k, chg, rad, nh) in d.atom_changes:
            old = g.atoms.get(k)
            if old is not None and old.n_h != nh:
                culprits.append(f"原子 {k}({old.elem}) 的 n_h {old.n_h}→{nh}")
        for k, atom in d.added_atoms.items():
            culprits.append(f"新增原子 {k}({atom.elem}) n_h={atom.n_h}")
        for k in d.removed_atoms:
            culprits.append(f"删除原子 {k}")
        hint = ("（可疑来源: " + "; ".join(culprits) + "）") if culprits else ""
        problems.append(f"元素不守恒: {diff_desc}{hint}")
        return None, problems

    # 4：电荷守恒
    qb, qa = total_charge(g), total_charge(out)
    if qb != qa:
        problems.append(f"电荷不守恒: {qb:+d}→{qa:+d}")
        return None, problems

    # 5：只报「新增」的价态违规
    if strict_valence:
        # ★ 用「违规原子的 key 集合」比较，而不是完整描述字符串
        #   （2026-11-29 第四轮审计 R1）：
        #   同一原子原本违规、Δ 改了它的电荷后仍违规，
        #   描述会从 "allowed=[2]" 变成 "allowed=[3]"，
        #   字符串差集会把「原有违规」误判为「新增违规」→ 误杀合法 Δ。
        #   实测：C(H3)-O(H3) + Na 的场景被错误拒绝。
        before_keys = valence_violation_keys(g)
        after_keys = valence_violation_keys(out)
        new_keys = sorted(after_keys - before_keys)
        if new_keys:
            # 把 key 映射回完整描述，便于定位
            after_desc = {}
            for desc in check_valence(out):
                after_desc[desc.split("(", 1)[0]] = desc
            detail = "; ".join(after_desc.get(k, k) for k in new_keys)
            problems.append("产生新的价态违规: " + detail)
            return None, problems

    return out, problems


def valence_violation_keys(g: Graph) -> set:
    """返回**价态违规原子的 key 集合**（不含键级问题）。

    用途：`apply_checked` 判断「Δ 是否新增了违规」。
    必须按 key 比较而不是按描述字符串——否则同一原子
    只是描述变了（allowed 列表随电荷变化）就会被误判为新增。

    ★ 2026-11-29 第四轮审计 R1：这是真实发生的误杀。
      实测场景：C(H3)-O(H3) + Na，其中 O 本来就违规（4 价）。
      Δ 把 O 电荷 0→+1（allowed 从 [2] 变 [3]），O 仍然违规，
      但描述字符串变了 → 旧代码判为「新增违规」→ 拒绝。
    """
    keys = set()
    for k, a in g.atoms.items():
        if _atom_valence_problem(g, k, a):
            keys.add(k)
    return keys


def total_charge(g: Graph) -> int:
    """总形式电荷。"""
    return sum(a.charge for a in g.atoms.values())


def element_tally(g: Graph) -> Dict[str, int]:
    """元素计数（含隐式 H）。

    ★ H 原子的 n_h 也计入（2026-11-29 第三轮审计 S20）：
      原实现只对 `elem != "H"` 加 n_h，于是「H 原子带 n_h」时会被静默漏算，
      元素守恒检查随之失效。显式 H 不该有 n_h，但**如果真有，必须计入**，
      而不是装作没看见。
    """
    out: Dict[str, int] = {}
    for a in g.atoms.values():
        out[a.elem] = out.get(a.elem, 0) + 1
        if a.n_h:
            out["H"] = out.get("H", 0) + a.n_h
    return out


# 允许的元素集合（2026-11-30 审计）
# 用 RDKit 的周期表作为唯一真源，避免手写名单漏元素。
# 这样 "Xx" 这类符号会被拒绝，而 Se/As/Ge 等少见但合法的元素仍可用。
# ★ 正确 API 是 `GetElementSymbol(i)`，不是 `GetAtomWithIdx`（后者不存在，
#   会导致静默走兜底分支，白名单只剩 48 个元素——实测过这个坑）。
try:
    _pt = Chem.GetPeriodicTable()
    ELEMENTS_OK = frozenset(
        _pt.GetElementSymbol(i) for i in range(1, 119)
    )
    del _pt
except Exception:                       # 极端情况下兜底
    ELEMENTS_OK = frozenset({
        "H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl",
        "Br", "I", "Se", "As", "Ge", "Sn", "Al", "Mg", "Li", "Na",
        "K", "Ca", "Fe", "Cu", "Zn", "Mn", "Co", "Ni", "Ti", "Pd",
        "Pt", "Ru", "Rh", "Ag", "Au", "Hg", "Cd", "Pb", "Bi",
        "Te", "Sb", "In", "Ga", "Tl", "Ba", "Sr", "Cs", "Rb",
    })


def check_atom_fields(g: Graph) -> List[str]:
    """检查原子字段的合法性（与价态无关的结构性约束）。

    检查项：
      - 显式 H 原子不应带隐式 H（n_h 必须为 0）
      - n_h 不能为负
      - 自由基数不能为负，且不能超过该原子的价电子数
      - 电荷不能是荒谬的极端值
    """
    bad = []
    # 各元素的价电子数（用于给自由基/电荷设上界）
    VALENCE_E = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7,
                 "Si": 4, "P": 5, "S": 6, "Cl": 7, "Br": 7, "I": 7}

    for k, a in g.atoms.items():
        # ★ 类型必须是整数（第五轮 V9）：
        #   实测 charge=0.5 的图能通过全部检查，
        #   而 total_charge 返回浮点会让电荷守恒比较变得不可靠。
        if not isinstance(a.charge, int):
            bad.append(f"{k}({a.elem}) 电荷不是整数: {a.charge!r}")
        if not isinstance(a.radicals, int):
            bad.append(f"{k}({a.elem}) 自由基数不是整数: {a.radicals!r}")
        if not isinstance(a.n_h, int):
            bad.append(f"{k}({a.elem}) n_h 不是整数: {a.n_h!r}")
        if not isinstance(a.isotope, int):
            bad.append(f"{k}({a.elem}) 同位素不是整数: {a.isotope!r}")
        elif not (0 <= a.isotope <= 300):
            bad.append(f"{k}({a.elem}) 同位素 {a.isotope} 超出范围 0–300")
        if not isinstance(a.chiral, int):
            bad.append(f"{k}({a.elem}) 手性标记不是整数: {a.chiral!r}")
        elif not (0 <= a.chiral <= 8):
            # RDKit ChiralType 只有 0–8
            bad.append(f"{k}({a.elem}) 手性标记 {a.chiral} 超出范围 0–8")
        # ★ key 必须非空（第五轮 V10）：
        #   materialize_h 用 f"{key}.h{i}" 造新 key，空 key 会造出 ".h0" 这种歧义名。
        if not k or not k.strip():
            bad.append(f"原子 key 为空或纯空白: {k!r}")

        if a.n_h < 0:
            bad.append(f"{k}({a.elem}) n_h 为负: {a.n_h}")
        if a.elem == "H" and a.n_h != 0:
            bad.append(f"{k}(H) 显式氢不应带 n_h: {a.n_h}")
        if a.radicals < 0:
            bad.append(f"{k}({a.elem}) 自由基数为负: {a.radicals}")

        ve = VALENCE_E.get(a.elem)
        if ve is not None:
            # 自由基不能超过价电子数（如 C 最多 4 个未成对电子）
            if a.radicals > ve:
                bad.append(f"{k}({a.elem}) 自由基数 {a.radicals} 超过价电子数 {ve}")
            # 电荷极端值：主族元素的电荷绝对值不超过价电子数 + 4
            # （留余量给非常规氧化态，但不允许 -100 这种）
            if abs(a.charge) > ve + 4:
                bad.append(f"{k}({a.elem}) 电荷 {a.charge:+d} 过于极端"
                           f"（上限 ±{ve + 4}）")
        else:
            # ★ 元素不在白名单里就是错误（2026-11-30 审计）
            #   原实现只有一个 `if ve is not None` 分支，元素不在表里
            #   就**完全跳过所有检查**——于是 "Xx" 这类根本不存在的元素
            #   能通过 validate_record 写进磁盘。
            #   化学上元素是有限集合，未知符号一定是数据错误
            #   （典型来源：SMILES 解析异常、序列化时下标错位）。
            if a.elem not in ELEMENTS_OK:
                bad.append(
                    f"{k} 元素符号非法: {a.elem!r}"
                    f"（不在允许的元素集合内）")
    return bad


# ---------------------------------------------------------------------------
# 派生：芳香判定
# ---------------------------------------------------------------------------
def aromatic_rings(mol: Chem.Mol) -> List[Tuple[Tuple[int, ...], bool]]:
    """按共轭体系判芳香，返回 [(环原子索引, 是否芳香)]。

    规则（已定）：
      - 判定单位是共轭体系，而非单个环
      - 五元杂芳环若不稠合 → 不当作芳香（用户决定）
      - 稠环一律按体系判
    """
    ri = mol.GetRingInfo()
    rings = ri.AtomRings()
    n_ring_of_atom: Dict[int, int] = {}
    for r in rings:
        for i in r:
            n_ring_of_atom[i] = n_ring_of_atom.get(i, 0) + 1

    out = []
    for r in rings:
        fused = sum(1 for i in r if n_ring_of_atom.get(i, 0) > 1) >= 2
        rdkit_arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
        if len(r) == 5 and not fused:
            # 五元杂芳环（非稠合）：按用户决定，不当作芳香
            out.append((r, False))
        else:
            out.append((r, rdkit_arom))
    return out


def check_valence(g: Graph) -> List[str]:
    """价态硬约束检查。返回违规原子列表。

    ## 两档策略（2026-11-29 实测修订）

    **严格档**（第一/二周期 + 常见元素）：精确匹配允许的价态集合。
      这些元素的价态规则明确，偏离即是错误。
      例：C 中性只能 4；O 中性只能 2；N 中性只能 3。

    **宽松档**（超价元素 S / P / Cl / Br / I）：只查上界与下界，不查精确值。
      原因：实测 PMechDB 11,694 条中有 23 条（0.20%）出现「S⁻ 5 键」
      「P 5 键」这类，都是化学上可接受的超价/带电物种，
      严格表会误杀。这些元素本就存在 3/4/5/6 等多种合法价态，
      且随电荷大幅变化，精确枚举不可靠。

    两档的区别只影响「误杀率」与「漏检率」的权衡：
      - 严格档误杀少（规则明确），漏检少
      - 宽松档误杀少（不查精确），漏检多（但仅限这些元素）
    """
    # ★ 前置：键级必须先合法。否则 1.5+1.5=3.0 会被误判成合法价态 3。
    bond_problems = check_bond_orders(g)
    if bond_problems:
        return bond_problems

    # 严格档：(元素, 电荷) -> 允许的「键级和 + 隐式H数」精确集合
    STRICT = _STRICT_TABLE
    # 宽松档：元素 -> 最大允许价态（上下界）
    LENIENT_MAX = _LENIENT_TABLE

    bad = []
    for k, a in g.atoms.items():
        msg = _atom_valence_problem(g, k, a)
        if msg:
            bad.append(msg)
    return bad


# 表放在函数外，供 check_valence 与 valence_violation_keys 共用，
# 避免两处定义漂移（第三轮审计教训：重复定义会产生不一致）。
_STRICT_TABLE = {
    ("H", 0): {1}, ("H", -1): {0}, ("H", 1): {0},
    ("B", 0): {3}, ("B", -1): {4}, ("B", 1): {2},
    ("C", 0): {4}, ("C", 1): {3}, ("C", -1): {3},
    ("N", 0): {3}, ("N", 1): {4}, ("N", -1): {2},
    ("O", 0): {2}, ("O", 1): {3}, ("O", -1): {1},
    ("F", 0): {1}, ("F", -1): {0},
    ("Si", 0): {4}, ("Si", 1): {3},
}
_LENIENT_TABLE = {"S": 6, "P": 6, "Cl": 7, "Br": 7, "I": 7,
                  "Se": 6, "As": 5}


def _atom_valence_problem(g: Graph, k: str, a: Atom) -> Optional[str]:
    """单个原子的价态检查。返回违规描述，合法则返回 None。

    ★ 抽出成独立函数（2026-11-29 第四轮审计 R1）：
      因为 `apply_checked` 需要「按原子 key 判断是否新增违规」，
      而描述字符串会随电荷变化（allowed 列表不同），不能用来比较。
      共用同一个判断逻辑可保证两个 API 行为一致。
    """
    total = g.bond_sum(k) + a.n_h

    allowed = _STRICT_TABLE.get((a.elem, a.charge))
    if allowed is not None:
        if a.radicals:
            vals = {v - a.radicals for v in allowed if v - a.radicals >= 0}
            # ★ 不能 `or allowed`（第三轮审计 S19）：
            #   自由基过大时 vals 为空，回退会让检查彻底失效。
            if not vals:
                return (f"{k}({a.elem}{a.charge:+d}) 自由基数 {a.radicals}"
                        f" 过大，无合法价态（allowed={sorted(allowed)}）")
        else:
            vals = set(allowed)
        if total not in vals:
            return (f"{k}({a.elem}{a.charge:+d}) valence={total} "
                    f"allowed={sorted(vals)}")
        return None

    vmax = _LENIENT_TABLE.get(a.elem)
    if vmax is not None:
        hi = vmax - (a.radicals or 0)
        if total > hi or total < 0:
            return (f"{k}({a.elem}{a.charge:+d}) valence={total} 超出上界 {hi}")
        return None

    # 未覆盖元素（金属等）：不做价态约束
    return None


def check_stereo_fields(g: Graph) -> List[str]:
    """检查立体字段的引用完整性与取值合法性。

    ★ 为什么需要（2026-11-30 第九轮 K7）：
      实测：手工构造 `stereo_bonds={("nope1","nope2"): 3}` 的图，
      `check_atom_fields` / `apply_checked` / `to_rdkit` **全部通过**
      （to_rdkit 静默跳过不存在的键），
      但 `signature()` 里带着这个幽灵标记 → 去重会被污染。

    检查项：
      - stereo_bonds / stereo_atoms / bond_dirs 的键必须真实存在
      - stereo_bonds 的键级必须是 2（E/Z 只对双键有意义）
      - stereo_atoms 的参考原子必须是真实原子
      - 取值必须在 RDKit 枚举范围内
    """
    bad = []

    for pair, st in g.stereo_bonds.items():
        if pair not in g.bonds:
            bad.append(f"stereo_bonds 引用了不存在的键 {pair}")
            continue
        if not isinstance(st, int) or not (0 <= st <= 7):
            bad.append(f"stereo_bonds[{pair}] 值 {st!r} 超出范围 0–7")
        elif g.bonds[pair] != 2:
            bad.append(f"stereo_bonds[{pair}] 标在键级 "
                       f"{g.bonds[pair]} 上（E/Z 只对双键有意义）")

    for pair, (a1, a2) in g.stereo_atoms.items():
        if pair not in g.bonds:
            bad.append(f"stereo_atoms 引用了不存在的键 {pair}")
        if a1 not in g.atoms or a2 not in g.atoms:
            bad.append(f"stereo_atoms[{pair}] 的参考原子不存在: {(a1, a2)}")

    for pair, bd in g.bond_dirs.items():
        if tuple(sorted(pair)) not in g.bonds:
            bad.append(f"bond_dirs 引用了不存在的键 {pair}")
        if not isinstance(bd, int) or not (0 <= bd <= 6):
            bad.append(f"bond_dirs[{pair}] 值 {bd!r} 超出范围 0–6")

    return bad


def check_bond_orders(g: Graph) -> List[str]:
    """检查所有键级是否合法（1/2/3）。

    ★ 为什么单独查（2026-11-29 对抗性自检）：
      check_valence 用「键级和」判价态，1.5 + 1.5 = 3.0 会被当成 3，
      与合法的 3 无法区分。所以**必须在价态之前先查键级**。
    """
    bad = []
    for (i, j), order in g.bonds.items():
        if order not in (1, 2, 3):
            bad.append(f"键 {i}-{j} 键级={order}（只允许 1/2/3）")
    for (i, j) in g.bonds:
        if i == j:
            bad.append(f"自环键 {i}-{i}")
        elif i not in g.atoms or j not in g.atoms:
            bad.append(f"键 {i}-{j} 引用了不存在的原子")
    return bad
