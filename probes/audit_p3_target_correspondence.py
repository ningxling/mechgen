# -*- coding: utf-8 -*-
"""P3 目标对应关系审计：模型到底有没有用上「带映射的目标产物」？

两部分，都只需 FlowER 官方 `flower_new_dataset/val.txt`（figshare 32513316 的 data.zip），
不需要本项目的缓存或 checkpoint：

A. 零学习基线（只要 RDKit）
   对每一步 G_t → G_{t+1}，看 gold 的键变化（键 + 新键级）是否全部落在
   diff(G_t, G_target) 中；再看「只枚举 diff 的 ≤4 键子集、池 ≤128」能覆盖多少步。
   这是**键级**口径：不含电荷/自由基补全、不做 H 等价归一，也不是本项目的
   指纹切分，因此只能作为量级参照，不能与 next_state.signature 命中率逐位比较。

B. Encoder 是否读取 corr_current_target（需要 torch）
   用真实 FlowER 首步构造样本，把 corr_current_target 打乱为同元素的错误对应，
   比较 current 原子表示。旧 Encoder（use_correspondence=False）应逐位不变，
   说明它看不到「哪个 current 原子在产物里是谁」；新开关应产生差异且可求导。

运行（仓库根目录）：
  python -X utf8 probes/audit_p3_target_correspondence.py --flower-val PATH/val.txt
  python -X utf8 probes/audit_p3_target_correspondence.py --flower-val PATH/val.txt --part a
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from math import comb
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PS = Chem.SmilesParserParams()
PS.removeHs = False


def read_chains(path: str, limit: int):
    chains = collections.OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            rxn, cid = line.rstrip("\n").rsplit("|", 1)
            r, p = rxn.split(">>")
            if cid not in chains and len(chains) >= limit:
                break
            chains.setdefault(cid, []).append((r, p))
    # 每条链最后一行是收尾空步（R == P），丢弃
    return [(cid, [s for s in steps if s[0] != s[1]]) for cid, steps in chains.items()]


def bond_view(smi: str):
    """map 号 → 键级（Kekulé）。任何原子无 map 或 Kekulé 失败返回 None。"""
    m = Chem.MolFromSmiles(smi, PS)
    if m is None:
        return None
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        return None
    mp = {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms()}
    if 0 in mp.values():
        return None
    bonds = {}
    for b in m.GetBonds():
        i, j = sorted((mp[b.GetBeginAtomIdx()], mp[b.GetEndAtomIdx()]))
        bonds[(i, j)] = int(b.GetBondTypeAsDouble())
    return set(mp.values()), bonds


def bond_diff(a, b):
    keys = set(a[1]) | set(b[1])
    return {k: b[1].get(k, 0) for k in keys if a[1].get(k, 0) != b[1].get(k, 0)}


def part_a(chains):
    n = exact = keys_in = none_in = first = first_exact = enum_hit = 0
    sizes, pools = [], []
    by_nb = collections.defaultdict(lambda: [0, 0])
    skipped = 0
    for _cid, steps in chains:
        if not steps:
            continue
        tgt = bond_view(steps[-1][1])
        if tgt is None:
            skipped += len(steps)
            continue
        for t, (r, p) in enumerate(steps):
            gr, gp = bond_view(r), bond_view(p)
            if gr is None or gp is None or gr[0] != tgt[0]:
                skipped += 1
                continue
            gold, D = bond_diff(gr, gp), bond_diff(gr, tgt)
            ok = all(D.get(k) == v for k, v in gold.items())
            n += 1; exact += ok
            keys_in += all(k in D for k in gold)
            none_in += not any(D.get(k) == v for k, v in gold.items())
            first += t == 0; first_exact += (t == 0 and ok)
            sizes.append(len(D))
            g = len(gold); grp = str(g) if g <= 3 else "4+"
            by_nb[grp][0] += 1; by_nb[grp][1] += ok
            m = len(D)
            pools.append(min(sum(comb(m, k) for k in range(1, min(4, m) + 1)), 128))
            if ok and 1 <= g <= 4 and sum(comb(m, k) for k in range(1, g)) + 1 <= 128:
                enum_hit += 1
    res = {
        "steps": n, "skipped": skipped,
        "gold_bonds_subset_of_diff": round(exact / n, 4),
        "gold_bond_keys_subset_of_diff": round(keys_in / n, 4),
        "gold_bonds_disjoint_from_diff": round(none_in / n, 4),
        "first_step_subset": round(first_exact / max(first, 1), 4),
        "diff_size_median": statistics.median(sizes),
        "diff_size_p90": sorted(sizes)[int(0.9 * len(sizes))],
        "by_bond_changes": {k: {"n": v[0], "subset": round(v[1] / v[0], 4)}
                            for k, v in sorted(by_nb.items())},
        "enum_diff_subsets_le4_pool128_coverage": round(enum_hit / n, 4),
        "enum_mean_pool": round(sum(pools) / len(pools), 1),
    }
    print("== A. 零学习基线：gold 键变化 ⊆ diff(G_t, G_target) ==")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def part_b(chains, n_samples: int = 6):
    import numpy as np
    import torch
    import mechgen.core as C
    from mechgen.p3 import features as F, batching as B
    from mechgen.p3.encoder import Encoder

    items = []
    for cid, steps in chains:
        if len(steps) < 2:
            continue
        g0 = C.from_rdkit(Chem.MolFromSmiles(steps[0][0], PS))
        gt = C.from_rdkit(Chem.MolFromSmiles(steps[-1][1], PS))
        if g0 is None or gt is None:
            continue
        items.append((cid, g0, gt))
        if len(items) >= n_samples:
            break
    vocab = F.FeatureVocab().fit([g for _c, g0, gt in items for g in (g0, gt)])
    samples = [B.make_sample(cid, 0, "original", g0, g0, gt, None, vocab) for cid, g0, gt in items]

    def shuffled(batch, rng):
        """同元素内打乱 current→target 对应：产物图不变，只有「谁变成谁」变了。"""
        b = dict(batch)
        corr = batch["corr_current_target"].copy()
        elem = batch["node_x_cat"][:, 0]  # 第 0 个类别字段为元素
        for s in range(batch["batch_size"]):
            lo, hi = batch["node_ptr"][s], batch["node_ptr"][s + 1]
            rows = np.where((corr[:, 0] >= lo) & (corr[:, 0] < hi))[0]
            for e in np.unique(elem[corr[rows, 1]]):
                rr = rows[elem[corr[rows, 1]] == e]
                corr[rr, 1] = corr[rng.permutation(rr), 1]
        b["corr_current_target"] = corr
        return b

    batch = B.collate(samples)
    bad = shuffled(batch, np.random.default_rng(0))
    moved = int((bad["corr_current_target"][:, 1] != batch["corr_current_target"][:, 1]).sum())
    cur = torch.as_tensor(batch["node_view"] == 0)
    out = {"samples": len(samples), "corr_pairs": int(len(batch["corr_current_target"])),
           "corr_pairs_reassigned": moved}
    for flag in (False, True):
        torch.manual_seed(0)
        enc = Encoder(vocab, d_model=64, n_layers=2, use_correspondence=flag).eval()
        with torch.no_grad():
            h1 = enc(batch)["node_h"][cur]
            h2 = enc(bad)["node_h"][cur]
        diff = float((h1 - h2).abs().max())
        out[f"use_correspondence={flag}: max|Δh_current|"] = diff
        if flag:
            enc.train()
            loss = enc(batch)["node_h"][cur].pow(2).mean()
            loss.backward()
            g = sum(float(p.grad.abs().sum()) for p in enc.corr.parameters() if p.grad is not None)
            out["corr_grad_abs_sum"] = g
    print("== B. 打乱 current↔target 对应后，current 原子表示是否改变 ==")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    assert moved > 0, "打乱没有生效，样本太小"
    assert out["use_correspondence=False: max|Δh_current|"] == 0.0, "旧 Encoder 居然读了 corr？"
    assert out["use_correspondence=True: max|Δh_current|"] > 0.0
    assert out["corr_grad_abs_sum"] > 0.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flower-val", required=True, help="flower_new_dataset/val.txt")
    ap.add_argument("--chains", type=int, default=10**9, help="只读前 N 条链")
    ap.add_argument("--part", choices=["a", "b", "ab"], default="ab")
    ap.add_argument("--out", default="", help="结果 JSON 路径（可选）")
    a = ap.parse_args(argv)
    chains = read_chains(a.flower_val, a.chains)
    res = {"source": Path(a.flower_val).name, "chains": len(chains)}
    if "a" in a.part:
        res["A_target_diff_baseline"] = part_a(chains)
    if "b" in a.part:
        res["B_encoder_correspondence"] = part_b(chains)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
