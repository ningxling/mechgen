# -*- coding: utf-8 -*-
"""FlowER 解析：把原始几步链转成 P2 记录的 graph0 + Δ序列。

## FlowER 原始格式

每行：`{反应物SMILES}>>{产物SMILES}|{链号}`

同一条链的多行共享链号 `N`，文件按链的顺序排列。
每条链的**最后一行是收尾空步**（R 与 P 相同），必须丢弃。

## 本模块做什么

1. 按 `|N` 还原链
2. 丢弃收尾空步（并统计丢弃了多少）
3. 每步 `from_rdkit` 转 Graph
4. 计算 Δ、校验连续性、记录失败类型
5. 产出可直接交给 `ChainWriter` 的记录

## 性能设计

全量 144 万行，逐行 `from_rdkit` 约 1–3 ms/分子，全量要 1–2 小时。
两条优化：

1. **同链内 SMILES 缓存**：上一步的产物 SMILES 常与下一步的反应物 SMILES 相同，
   直接复用已解析的 Graph，省掉一半解析。
2. **SMILES 快速连续性判断**：若 `P_i. smiles == R_{i+1}.smiles` 直接判连续，
   不必算 signature（signature 要排序整个图，比字符串比慢得多）。

## 状态定义

| status | 含义 |
|---|---|
| `ok` | 全部解析成功且全链连续 |
| `continuity_break` | 有断裂，但每步都能解析、能生成 Δ |
| `parse_fail` | 有分子解析失败 |
| `delta_fail` | Δ 生成后 apply 不回去 |
| `empty` | 没有有效步（全是空步或全解析失败）|
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import mechgen.core as C
from mechgen.p2.schema import expect_of
from mechgen.p2.normalize_h import align_h_labels
from mechgen.p2.normalize_resonance import align_resonance

PS = Chem.SmilesParserParams()
PS.removeHs = False

# FlowER 在 zip 里的路径
INNER_DATA_ZIP = "data.zip"

# ★ 默认用 flower_new_dataset（2026-11-30 决定）
#
#   官方说明（figshare 32513316）：
#     flower_dataset     — 复现论文用的原始数据
#     flower_new_dataset — 修正版，修正了机理模板中的小错误
#   DESY 官方用法文档也是 DATA_NAME=flower_new_dataset。
#   Nature 论文补充材料给的规模 257,159 链 / 1,933,781 步 与 new_dataset 一致。
#
#   实测差异（各 8000 行）：
#     flower_dataset     链 1454，平均 4.23 步，链级连续率 58.2%
#     flower_new_dataset 链 1133，平均 5.73 步，链级连续率 47.7%
#   新版连续性更低是因为链更长更完整，不是质量问题。
DATASET_DEFAULT = "flower_new_dataset"
DATASET_DIRS = {
    "flower_dataset": "data/flower_dataset",
    "flower_new_dataset": "data/flower_new_dataset",
}

SPLIT_FILES = {
    f"train": f"{DATASET_DIRS[DATASET_DEFAULT]}/train.txt",
    "val": f"{DATASET_DIRS[DATASET_DEFAULT]}/val.txt",
    "test": f"{DATASET_DIRS[DATASET_DEFAULT]}/test.txt",
}


def split_files(dataset: str = DATASET_DEFAULT) -> Dict[str, str]:
    """返回某数据集的 split → 内层路径。"""
    if dataset not in DATASET_DIRS:
        raise FlowerError(
            f"未知数据集: {dataset}（应为 {list(DATASET_DIRS)}）")
    d = DATASET_DIRS[dataset]
    return {k: f"{d}/{k}.txt" for k in ("train", "val", "test")}


class FlowerError(Exception):
    pass


# 状态严重度：数字越大越严重。多个问题同时出现时取最严重者。
# 理由：delta_fail（无可用数据）> parse_fail（有行丢失）>
#       continuity_break（链断但有可用数据）> ok
_STATUS_RANK = {
    "ok": 0,
    "continuity_break": 1,
    "parse_fail": 2,
    "check_fail": 3,
    "delta_fail": 4,
    "empty": 5,
    "special_block": 6,     # 非机理块，优先级最高（不该被其他状态覆盖）
    "map_conflict": 7,      # map 号元素冲突，数据不可用
}


def _worse(a: str, b: str) -> str:
    """返回两者中更严重的状态。"""
    return a if _STATUS_RANK.get(a, 0) >= _STATUS_RANK.get(b, 0) else b


# ---------------------------------------------------------------------------
@dataclass
class ChainDiag:
    """一条链的解析诊断。"""
    chain_id: str = ""
    status: str = "ok"
    source_line: int = 0
    raw_lines: int = 0
    n_empty: int = 0          # 丢弃的空步数
    n_parse_fail: int = 0     # 解析失败的分子数
    n_break: int = 0          # 断裂数
    breaks: List[str] = field(default_factory=list)   # 断裂类型
    # ★ map 号元素冲突（2026-11-30）：同一 map 号在不同步代表不同元素。
    #   实测 val 0.07%、test 0.13% 的链有此问题（典型 RXNMapper 映射错误）。
    #   Delta 无法表达元素变化，若放过去会产出「4 配位氢」这种荒谬结构。
    n_map_conflict: int = 0
    map_conflicts: List[str] = field(default_factory=list)
    # ★ 共振式等价的连接数（2026-11-30）：视为连续，不计断裂
    n_resonance: int = 0
    # ★ 桥接步统计（2026-11-30 重写为「插入独立桥接步」）
    n_bridge_steps: int = 0      # 插入的桥接步数量
    bridge_atoms: int = 0        # 桥接步的总变化数（原子+键）
    bridge_fail: int = 0         # 无法表达/应用的桥接次数
    n_h_normalized: int = 0      # H 等价类归一化重标号的原子数（阶段3）
    n_res_aligned: int = 0       # 共振式对齐改写的步数（阶段3）
    res_saved: int = 0           # 共振对齐消除的变化处数（阶段3）

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id, "status": self.status,
            "source_line": self.source_line, "raw_lines": self.raw_lines,
            "n_empty": self.n_empty, "n_parse_fail": self.n_parse_fail,
            "n_break": self.n_break, "breaks": self.breaks[:10],
            "n_map_conflict": self.n_map_conflict,
            "map_conflicts": self.map_conflicts[:10],
            "n_resonance": self.n_resonance,
            "n_bridge_steps": self.n_bridge_steps,
            "bridge_atoms": self.bridge_atoms,
            "bridge_fail": self.bridge_fail,
            "n_h_normalized": self.n_h_normalized,
            "n_res_aligned": self.n_res_aligned,
            "res_saved": self.res_saved,
        }


def _open_flower_text(flower_zip: str | Path, split: str,
                      dataset: str = DATASET_DEFAULT) -> io.TextIOWrapper:
    """打开 FlowER 里某个 split 的文本流（zip 套 zip）。

    ★ 流式读，不把 data.zip 整体载入内存（审计 F7）：
      data.zip 是 STORED（未压缩，238 MB），`ZipFile.open()` 返回
      **可 seek** 的 ZipExtFile，能直接喂给内层 `ZipFile`。
      旧实现用 `outer.read()` 会白占 238 MB。

      若某个版本把 data.zip 压成 DEFLATED，就无法 seek；此时降级为
      读入内存（罕见，且只在非默认打包方式下发生）。
    """
    files = split_files(dataset)
    if split not in files:
        raise FlowerError(f"未知 split: {split}（应为 {list(files)}）")

    outer = zipfile.ZipFile(str(flower_zip))
    try:
        if INNER_DATA_ZIP not in outer.namelist():
            raise FlowerError(f"{flower_zip} 里找不到 {INNER_DATA_ZIP}")

        info = outer.getinfo(INNER_DATA_ZIP)
        if info.compress_type == zipfile.ZIP_STORED:
            # 优先流式
            stream = outer.open(INNER_DATA_ZIP)
        else:
            # 压缩过 → 必须解压到内存（少见）
            stream = io.BytesIO(outer.read(INNER_DATA_ZIP))

        try:
            inner = zipfile.ZipFile(stream)
        except Exception:
            stream.close()
            raise

        name = files[split]
        if name not in inner.namelist():
            inner.close()
            stream.close()
            raise FlowerError(f"data.zip 里找不到 {name}")

        f = inner.open(name)
        text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
        # 挂上需要按顺序关闭的对象
        text._inner_zip = inner          # type: ignore[attr-defined]
        text._outer_zip = outer          # type: ignore[attr-defined]
        text._stream = stream            # type: ignore[attr-defined]
        return text
    except Exception:
        try:
            outer.close()
        except Exception:
            pass
        raise


def iter_raw_chains(flower_zip: str | Path, split: str = "train",
                    max_lines: Optional[int] = None,
                    dataset: str = DATASET_DEFAULT
                    ) -> Iterator[Tuple[str, str, List[str], int]]:
    """按链产出 (chain_id, 原始链号, [原始行...], 首行行号)。

    原始行格式：`R>>P`（已去掉 `|N` 后缀）。

    ★ chain_id 用 {dataset}:{split}:{序号}，**不用原始链号**。
      实测 FlowER 的链号 `|N` 在单个 split 内也会重复
      （train 前 2 万行有 10 个重复、val 17 个、test 29 个），
      直接拿它当唯一键会冲突。原始链号放进返回值第 2 项，供追溯。
    """
    text = _open_flower_text(flower_zip, split, dataset=dataset)
    try:
        cur_num: Optional[str] = None
        buf: List[str] = []
        first_line = 0
        n = 0
        seq = 0
        for line in text:
            n += 1
            if max_lines is not None and n > max_lines:
                break
            s = line.rstrip("\n")
            if not s or "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            num = num.strip()
            if ">>" not in body:
                continue
            if num != cur_num:
                if cur_num is not None and buf:
                    seq += 1
                    yield f"{dataset}:{split}:{seq:06d}", cur_num, buf, first_line
                cur_num = num
                buf = []
                first_line = n
            buf.append(body)
        if cur_num is not None and buf:
            seq += 1
            yield f"{dataset}:{split}:{seq:06d}", cur_num, buf, first_line
    finally:
        for attr in ("_inner_zip", "_stream", "_outer_zip"):
            obj = getattr(text, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        try:
            text.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
def _g(smi: str) -> Optional[C.Graph]:
    m = Chem.MolFromSmiles(smi, PS)
    if m is None:
        return None
    return C.from_rdkit(m)


def parse_chain(chain_id: str, lines: List[str], first_line: int,
                check_continuity: bool = True,
                chain_num: str = "",
                normalize_h: bool = True,
                normalize_res: bool = True
                ) -> Tuple[Optional[C.Graph], List[Tuple[C.Delta, str, str]],
                           ChainDiag]:
    """把一条原始链解析成 (graph0, [(delta, expect, kind)], diag)。

    失败时 graph0 为 None，diag 说明原因。

    ★ 特殊聚合块（2026-11-30 发现）：
      FlowER 的链号不全是数字，还有 `PC` / `PM` / `RS` / `RC` 四个标记
      （train 共 31,674 行、test 2,429 行）。这些**不是机理链**，
      而是把多个不同反应拼在一起的块：块内相邻行的分子完全不同
      （原子集合不同），第一步后就断裂且无法表达。

      若正常解析，它们会产出 1–4 个毫无意义的步，并污染生成率统计
      （这正是「90.4%」那个错误数字的来源之一）。

      所以这里直接判为 `special_block`，**不产出任何 Δ**，
      记录仍保留（带原始行数）以便审计。
    """
    diag = ChainDiag(chain_id=chain_id, source_line=first_line,
                     raw_lines=len(lines))

    # ★ 特殊聚合块：链号非纯数字
    if chain_num and not str(chain_num).isdigit():
        diag.status = "special_block"
        return None, [], diag

    # 1) 逐步解析成 (R_graph, P_graph)，丢空步
    #    同时记下每一步的 SMILES，用于连续性快速判断
    pairs: List[Tuple[C.Graph, C.Graph]] = []
    pair_smis: List[Tuple[str, str]] = []
    # SMILES 缓存：同一条链内，同一个 SMILES 只解析一次
    cache: Dict[str, Optional[C.Graph]] = {}
    # map 号 → 元素（跨步检查一致性）
    map_elems: Dict[int, str] = {}

    def get(smi: str) -> Optional[C.Graph]:
        if smi in cache:
            return cache[smi]
        g = _g(smi)
        cache[smi] = g
        return g

    for body in lines:
        if ">>" not in body:
            continue
        rs, ps = body.split(">>", 1)
        # ★ 快速路径：SMILES 字面相同 → 一定是空步，不用解析
        if rs == ps:
            diag.n_empty += 1
            continue
        rg, pg = get(rs), get(ps)
        if rg is None or pg is None:
            diag.n_parse_fail += 1
            continue
        # 字面不同但化学上相同（不同写法）→ 仍需 signature 比对
        if rg.signature() == pg.signature():
            diag.n_empty += 1
            continue
        pairs.append((rg, pg))
        pair_smis.append((rs, ps))

        # ★ 检查 map 号元素一致性（2026-11-30 发现的真实数据问题）
        #   FlowER 有约 0.1% 的链，同一个 map 号在不同步代表不同元素
        #   （典型 RXNMapper 映射错误）。Delta 无法表达元素变化，
        #   若放过去会产出「4 配位氢」这类荒谬结构。
        for g in (rg, pg):
            for a in g.atoms.values():
                if not a.map_id:
                    continue
                prev = map_elems.get(a.map_id)
                if prev is None:
                    map_elems[a.map_id] = a.elem
                elif prev != a.elem:
                    diag.n_map_conflict += 1
                    if len(diag.map_conflicts) < 10:
                        diag.map_conflicts.append(
                            f"m{a.map_id}: {prev}→{a.elem}")

    if not pairs:
        diag.status = "empty"
        return None, [], diag

    # ★ map 号冲突：数据不可用，直接拒绝（2026-11-30）
    if diag.n_map_conflict > 0:
        diag.status = "map_conflict"
        return None, [], diag

    # 解析失败优先于后续的断裂判断（数据丢失比链断裂更严重）
    if diag.n_parse_fail > 0:
        diag.status = "parse_fail"

    # 2) 连续性检查 + 生成 Δ
    g0 = pairs[0][0]
    deltas: List[Tuple[C.Delta, str, str]] = []
    cur = g0
    cur_sig = g0.signature()          # ★ 缓存，避免每步重算（O(n log n) 的排序）
    prev_p_smi = pair_smis[0][1] if pair_smis else ""

    for idx, (rg, pg) in enumerate(pairs):
        if idx > 0 and check_continuity:
            r_smi = pair_smis[idx][0]
            # ★ 快速路径：SMILES 字符串相同 → 一定是同一分子，跳过 signature
            #   （FlowER 的链大多字符串连续，实测能省掉大部分签名计算）
            if r_smi == prev_p_smi:
                pass
            elif rg.signature() != cur_sig:
                # ═══════════════════════════════════════════════════════
                # ★ 插入独立桥接步（2026-11-30 重写，替代原来的「合并」）
                #
                # 原实现只计数、不修正，然后 `d = C.diff(cur, pg)`——
                # 这一个 Δ 跨越了「cur → rg」和「rg → pg」两段，
                # 把桥接变化和真实基元步**合并**了。
                #
                # 实测危害（链 492 第 21 步）：
                #   纯原始步   = 4 处变化（干净的单步）
                #   桥接       = 26 处变化（含 15 处非环成键/断键 = FlowER 真漏了一步）
                #   合并后     = 22 处 ← 两件事都毁了，化学上不自洽
                #
                # 现在改为：先插入 `Δ_bridge = diff(cur, rg)` 并标 kind="bridge"，
                # 再算 `Δ_original = diff(rg, pg)`。这样
                #   kind="original" 的每一步都是纯 FlowER 基元步（实测 3–6 处变化）
                #   kind="bridge"   的就是「数据缺口填充」，可被训练时单独过滤
                # ═══════════════════════════════════════════════════════
                is_res, why = C.resonance_equivalent(cur, rg)
                if is_res:
                    diag.n_resonance += 1
                    bridge_kind = "resonance"
                else:
                    diag.n_break += 1
                    bridge_kind = _break_kind(cur, rg)
                    if len(diag.breaks) < 10:
                        diag.breaks.append(bridge_kind)

                # 算桥接 Δ，并验证可应用
                # ★ H 等价类归一化（阶段 3，2026-12-01）：
                #   同一重原子上的 H 化学等价，RXNMapper 编号任意。
                #   先把 rg 的 H 标号对齐到 cur，避免虚假的 H 增删。
                rg_use = rg
                if normalize_h:
                    rg_use, _rl = align_h_labels(cur, rg)
                    diag.n_h_normalized += len(_rl)
                if normalize_res:
                    rg_use, _ri = align_resonance(cur, rg_use)
                    if _ri.get("changed"):
                        diag.n_res_aligned += 1
                        diag.res_saved += (_ri.get("size_before", 0)
                                           - _ri.get("size_after", 0))
                try:
                    d_b = C.diff(cur, rg_use)
                except C.ElementMismatchError:
                    # 元素不同 → 无法用 Δ 表达，截断（保留已积累的前缀）
                    diag.bridge_fail += 1
                    if deltas:
                        diag.status = _worse(diag.status, "continuity_break")
                        if len(diag.breaks) < 10:
                            diag.breaks.append("bridge_elem_mismatch")
                        break
                    diag.status = "delta_fail"
                    return None, [], diag

                nxt_b, _ = C.apply_checked(cur, d_b, strict_valence=False)
                if nxt_b is None:
                    diag.bridge_fail += 1
                    if deltas:
                        diag.status = _worse(diag.status, "continuity_break")
                        if len(diag.breaks) < 10:
                            diag.breaks.append("bridge_apply_fail")
                        break
                    diag.status = "delta_fail"
                    return None, [], diag

                deltas.append((d_b, expect_of(rg_use), "bridge"))
                diag.n_bridge_steps += 1
                diag.bridge_atoms += sum(d_b.size())
                cur = rg_use                  # ← 对齐到这一步的原始反应物
                cur_sig = rg_use.signature()

        # ★ 现在 cur 一定等于 rg（要么本来就等，要么刚被桥接对齐），
        #   所以这个 Δ 是**纯原始步**。
        # ★ H 等价类归一化：把 pg 的 H 标号对齐到 cur。
        #   实测 val：515/17,652 步受益，Δ≥9 的步从 314 降到 134（−57%）。
        pg_use = pg
        if normalize_h:
            pg_use, _rl = align_h_labels(cur, pg)
            diag.n_h_normalized += len(_rl)
        if normalize_res:
            pg_use, _ri = align_resonance(cur, pg_use)
            if _ri.get("changed"):
                diag.n_res_aligned += 1
                diag.res_saved += (_ri.get("size_before", 0)
                                   - _ri.get("size_after", 0))
        d = C.diff(cur, pg_use)
        nxt, _ = C.apply_checked(cur, d, strict_valence=False)
        if nxt is None:
            if deltas:
                # 有可用前缀 → 保留。状态取「当前状态」与「continuity_break」
                # 中更严重者（不覆盖已有的 parse_fail）
                diag.status = _worse(diag.status, "continuity_break")
                if len(diag.breaks) < 10:
                    diag.breaks.append("cannot_express")
                break
            # 第一步就走不通 → 这条链没有可用数据
            diag.status = "delta_fail"
            return None, [], diag
        # 目标状态的 signature 只算一次，同时供 expect 和下一步的连续性比较用
        new_sig = pg_use.signature()
        deltas.append((d, expect_of(pg_use, signature=new_sig), "original"))
        cur = pg_use
        cur_sig = new_sig
        prev_p_smi = pair_smis[idx][1]

    if diag.n_break > 0:
        diag.status = _worse(diag.status, "continuity_break")
    return g0, deltas, diag


def _break_kind(a: C.Graph, b: C.Graph) -> str:
    """给断裂分类（用于统计）。

    ★ 必须容忍两类异常情况：

    1. **两侧原子集合不同**（2026-11-30 阶段 1 崩溃教训）：
       断裂时 `b`（下一步的反应物）可能有 `a` 里不存在的原子，
       直接 `a.atoms[i]` 会 KeyError。实测在 240,000 链处崩过一次。

    2. **两侧元素不同**（2026-11-30 修 diff 后新增）：
       `C.diff` 现在会在同一 map 号元素不同时抛 ElementMismatchError。
       本函数**在断裂时**被调用，正是两侧最可能不一致的时候，
       若不接住就会让整条链解析崩溃——而这里只是为了「统计分类」，
       不该有崩溃的权力。

       （注意：`parse_chain` 有 map_conflict 前置检查，
        坏链通常在进入主循环前就被拦下了。但 `_break_kind` 仍在
        `check_continuity=True` 的路径上被调用，必须有兜底。）
    """
    try:
        d = C.diff(a, b)
    except C.ElementMismatchError:
        # map 号在两分子间改了元素 —— 对分类而言等价于「原子集合不同」
        return "elem_mismatch"

    if not d.bond_changes and not d.atom_changes:
        return "no_change_but_diff_sig"

    # 只保留两端都在 a 里的键变化
    known = [(i, j) for (i, j, o) in d.bond_changes
             if i in a.atoms and j in a.atoms]
    unknown = len(d.bond_changes) - len(known)
    if unknown > 0 or d.added_atoms or d.removed_atoms:
        return "different_atoms"      # 原子集合不同（真实缺步的典型形态）

    if not d.bond_changes:
        return "atom_only"

    h_bonds = all(a.atoms[i].elem == "H" or a.atoms[j].elem == "H"
                  for (i, j) in known)
    if h_bonds:
        return "h_shift"
    if not d.atom_changes:
        return "bond_only"
    return "bond_and_atom"


# ---------------------------------------------------------------------------
def to_record(chain_id: str, g0: Optional[C.Graph],
              deltas: List[Tuple[C.Delta, str, str]], diag: ChainDiag,
              split: str, heavy_atoms: int = 0,
              fingerprint: str = "", chain_num: str = "") -> Dict[str, Any]:
    """组装成 schema 记录。"""
    from mechgen.p2.schema import make_record

    return make_record(
        chain_id=chain_id, status=diag.status, graph0=g0, deltas=deltas,
        provenance={
            "source_file": split_files().get(split, "").split("/")[-1],
            "source_chain_num": chain_num,
            "source_line": diag.source_line,
            "h_added": 0,
            "normalized": [],
        },
        meta={
            "split": split,
            "heavy_atoms": heavy_atoms or (
                sum(1 for v in g0.atoms.values() if v.elem != "H") if g0 else 0),
            "fingerprint": fingerprint,
            "diag": diag.as_dict(),
        },
    )


def heavy_count(g: C.Graph) -> int:
    return sum(1 for v in g.atoms.values() if v.elem != "H")
