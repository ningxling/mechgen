# -*- coding: utf-8 -*-
"""P3 提议器：反应中心 + 动作头（首版键级+电荷+自由基，用户决策2）+ beam 多编辑组合。

规范§5.1/§5.2：原子参与分数、已有键断/升降、有向原子对成键、charge/radical 变化。
beam 组合：廉价扩展偏序 Δ（不执行），按分数保留 top-B；只对最终 top 池 apply_checked。
输入含当前+目标编码，不含 gold Δ。候选去重见 candidate.py。
"""
from __future__ import annotations
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import mechgen.core as C
from mechgen.p3 import candidate as K

CHARGE_CLASSES = [-2, -1, 0, 1, 2]
RADICAL_CLASSES = [0, 1, 2]
ORDER_CLASSES = [0, 1, 2, 3]


def _mlp(d_in, d_out, d_h=128):
    return nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Linear(d_h, d_out))


class Proposer(nn.Module):
    def __init__(self, d_model: int = 128, top_pairs: int = 120, n_center: int = 16,
                 d_h: int = None):
        super().__init__()
        d_h = d_h or max(128, d_model)  # 隐藏维随 d_model 成比例（小模型保持 128）
        self.center = _mlp(d_model, 1, d_h)
        self.charge = _mlp(d_model, len(CHARGE_CLASSES), d_h)
        self.radical = _mlp(d_model, len(RADICAL_CLASSES), d_h)
        self.bond = _mlp(2 * d_model, len(ORDER_CLASSES), d_h)
        self.pair = _mlp(2 * d_model, len(ORDER_CLASSES), d_h)
        self.top_pairs = top_pairs
        self.n_center = n_center
        self.d_h = d_h

    def forward(self, enc_out: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
        h = enc_out["node_h"]; nv = enc_out["node_view"]; ns = enc_out["node_sample"]
        dev = h.device
        ei = torch.as_tensor(batch["edge_index"], dtype=torch.long, device=dev)
        es = torch.as_tensor(batch.get("edge_sample", torch.zeros(ei.shape[1])), dtype=torch.long, device=dev)
        cur = torch.where(nv == 0)[0]
        cur_sample = ns[cur]
        center_logit = self.center(h[cur]).squeeze(-1)
        out = {
            "cur_idx": cur, "cur_sample": cur_sample,
            "center_logit": center_logit,
            "charge_logit": self.charge(h[cur]),
            "radical_logit": self.radical(h[cur]),
        }
        ev = torch.as_tensor(batch.get("edge_view", torch.zeros(ei.shape[1])), dtype=torch.long, device=dev)
        cur_e = torch.where(ev == 0)[0]
        out["bond_edge"] = cur_e; out["bond_sample"] = es[cur_e]
        if cur_e.numel() and ei.shape[1]:
            u, v = ei[0, cur_e], ei[1, cur_e]
            out["bond_logit"] = self.bond(torch.cat([h[u], h[v]], dim=-1))
        else:
            out["bond_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        # ③ 批安全 pair 头向量化：批 topk 选中心 + triu 批量成对（替代逐样本 Python 循环）
        bs = int(batch["batch_size"])
        pair_local, pair_sample, pu, pv = _pairs_vectorized(
            center_logit, cur_sample, cur, bs, self.n_center, self.top_pairs, dev)
        out["pair_local"] = pair_local
        out["pair_sample"] = pair_sample
        if pu.numel():
            out["pair_logit"] = self.pair(torch.cat([h[pu], h[pv]], dim=-1))
        else:
            out["pair_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        return out


def _pairs_vectorized(center_logit, cur_sample, cur, bs, n_center, top_pairs, dev):
    """批 topk + triu 成对（与 _pairs_loop 逐样本等价，round(1e-5) 稳定 topk 同分）。"""
    N = cur.numel()
    counts = torch.bincount(cur_sample, minlength=bs)
    maxn = int(counts.max().item()) if N else 0
    if maxn < 2:
        return [], torch.zeros(0, dtype=torch.long, device=dev), \
            torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, dtype=torch.long, device=dev)
    cum = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), counts.cumsum(0)[:-1]])
    colrank = torch.arange(N, device=dev) - cum[cur_sample]
    curmat = torch.zeros(bs, maxn, dtype=torch.long, device=dev)
    validc = torch.zeros(bs, maxn, dtype=torch.bool, device=dev)
    curmat[cur_sample, colrank] = cur
    validc[cur_sample, colrank] = True
    center_pad = torch.full((bs, maxn), float("-inf"), device=dev)
    center_pad[cur_sample, colrank] = center_logit
    cs_r = (center_pad * 1e5).round() / 1e5
    cs_r = torch.where(validc, cs_r, torch.full_like(cs_r, float("-inf")))
    # float64 + 索引微 epsilon：同分确定按低局部索引 tie-break（float32 会吸收 epsilon）
    cs_r = cs_r.double() - torch.arange(maxn, device=dev, dtype=torch.float64).unsqueeze(0) * 1e-9
    k = min(n_center, maxn)
    tc = torch.topk(cs_r, k, dim=1).indices            # [bs, k] 局部列索引
    ii, jj = torch.triu_indices(k, k, offset=1, device=dev)
    a = tc[:, ii]; b = tc[:, jj]                        # [bs, npairs]
    ncs = counts.unsqueeze(1)
    vp = (a < ncs) & (b < ncs) & (ncs >= 2)
    vp = vp & (torch.arange(len(ii), device=dev).unsqueeze(0) < top_pairs)
    psamp, pidx = torch.where(vp)
    a_sel = a[psamp, pidx]; b_sel = b[psamp, pidx]
    pair_local = list(zip(a_sel.tolist(), b_sel.tolist()))
    pu = curmat[psamp, a_sel]; pv = curmat[psamp, b_sel]
    return pair_local, psamp, pu, pv


def _pairs_loop(center_logit, cur_sample, cur, bs, n_center, top_pairs, dev):
    """旧逐样本 pair 选择（审计参考，与 _pairs_vectorized 等价）。"""
    pair_local = []; pair_sample = []; pu_list = []; pv_list = []
    for s in range(bs):
        scur = torch.where(cur_sample == s)[0]
        if scur.numel() < 2:
            continue
        cs_r = (center_logit[scur] * 1e5).round() / 1e5
        cs_r = cs_r.double() - torch.arange(scur.numel(), device=dev, dtype=torch.float64) * 1e-9
        tc = torch.topk(cs_r, min(n_center, scur.numel())).indices
        pairs = [(int(a), int(b)) for ii, a in enumerate(tc) for b in tc[ii + 1:]]
        pairs = pairs[:top_pairs]
        for (a, b) in pairs:
            pair_local.append((a, b)); pair_sample.append(s)
            pu_list.append(int(cur[scur[a]])); pv_list.append(int(cur[scur[b]]))
    return pair_local, torch.tensor(pair_sample, dtype=torch.long, device=dev), \
        torch.tensor(pu_list, dtype=torch.long, device=dev), torch.tensor(pv_list, dtype=torch.long, device=dev)


def slice_prop_out(prop_out: Dict[str, Any], s: int, batch: Dict[str, Any]) -> Dict[str, Any]:
    """从批安全 prop_out 切出样本 s 的单样本旧格式（供 proposal_loss/_collect_edits 复用）。"""
    cm = prop_out["cur_sample"] == s
    bm = prop_out["bond_sample"] == s
    pm = prop_out["pair_sample"] == s
    bond_edge_local = prop_out["bond_edge"][bm] - int(batch["edge_ptr"][s])
    pidx = torch.where(pm)[0].tolist()
    return {
        "center_logit": prop_out["center_logit"][cm],
        "charge_logit": prop_out["charge_logit"][cm],
        "radical_logit": prop_out["radical_logit"][cm],
        "bond_edge": bond_edge_local,
        "bond_logit": prop_out["bond_logit"][bm],
        "pair_local": [prop_out["pair_local"][i] for i in pidx],
        "pair_logit": prop_out["pair_logit"][pm],
    }


def _collect_edits(prop_out, batch, g_t, cur_keys, top_edits=48):
    """收集带分数的编辑：atom charge/radical、已有键 order、top 中心新键。"""
    edits: List[Tuple[float, str, tuple]] = []
    cl = prop_out["charge_logit"].detach(); rl = prop_out["radical_logit"].detach()
    for ci, k in enumerate(cur_keys):
        a = g_t.atoms[k]
        for c_idx, c in enumerate(CHARGE_CLASSES):
            if c != a.charge:
                edits.append((float(cl[ci, c_idx]), "atom", (k, c, a.radicals, a.n_h)))
        for r_idx, r in enumerate(RADICAL_CLASSES):
            if r != a.radicals:
                edits.append((float(rl[ci, r_idx]), "atom", (k, a.charge, r, a.n_h)))
    bl = prop_out.get("bond_logit"); be = prop_out.get("bond_edge")
    if bl is not None:
        bl = bl.detach()
    ei = batch["edge_index"]
    if bl is not None and bl.shape[0]:
        for j in range(bl.shape[0]):
            eidx = int(be[j]); u, v = int(ei[0, eidx]), int(ei[1, eidx])
            ku, kv = cur_keys[u], cur_keys[v]
            old = g_t.bonds.get((ku, kv), g_t.bonds.get((kv, ku), 0))
            for o_idx, o in enumerate(ORDER_CLASSES):
                if o != old:
                    edits.append((float(bl[j, o_idx]), "bond", (ku, kv, o)))
    pl = prop_out.get("pair_logit"); pp = prop_out.get("pair_local", [])
    if pl is not None:
        pl = pl.detach()
    if pl is not None and pl.shape[0]:
        for j, (a, b) in enumerate(pp):
            ku, kv = cur_keys[a], cur_keys[b]
            if (ku, kv) in g_t.bonds or (kv, ku) in g_t.bonds:
                continue
            for o_idx, o in enumerate(ORDER_CLASSES):
                if o > 0:
                    edits.append((float(pl[j, o_idx]), "bond", (ku, kv, o)))
    edits.sort(key=lambda x: -x[0])
    return edits[:top_edits]


def _state_key(ae, be):
    atom = tuple(sorted((k, c, r, nh) for k, (c, r, nh) in ae.items()))
    bond = tuple(sorted((min(i, j), max(i, j), o) for (i, j, o) in be.values()))
    return (atom, bond)


def _dedup_top(pool, width):
    seen = set(); uniq = []
    for st in pool:
        k = _state_key(st[0], st[1])
        if k in seen:
            continue
        seen.add(k); uniq.append(st)
        if len(uniq) >= width:
            break
    return uniq


def generate_candidates(prop_out: Dict[str, Any], batch: Dict[str, Any],
                        g_t: C.Graph, cur_keys: List[str],
                        beam_width: int = 128, max_actions: int = 8,
                        top_edits: int = 96, max_pool: int = 128,
                        charge_balance: bool = True) -> List[K.CandidateStep]:
    """§5.2 beam 多编辑组合 + 电荷守恒治理（诊断：非法候选 100% 电荷不守恒）。

    L1（charge_balance 无关，始终启用）：电荷守恒硬预筛 + 预算按合法候选计 + 宽 beam。
    L2（charge_balance=True）：电荷平衡引导 beam + 电荷补全，让组合天然趋向 Σ电荷=0。
    电荷守恒是 apply_checked 强制的硬律，预筛只提前拒注定非法者，不丢合法候选（非§7.8启发式剪枝）。
    """
    if not cur_keys:
        return []
    edits = _collect_edits(prop_out, batch, g_t, cur_keys, top_edits)
    if not edits:
        return []

    # 预计算每个编辑的电荷增量；按增量分组供电荷补全用（L2）
    edit_delta: List[int] = []
    charge_by_delta: Dict[int, List] = {}
    for (s, kind, payload) in edits:
        if kind == "atom":
            k, c, r, nh = payload
            dl = c - g_t.atoms[k].charge
            charge_by_delta.setdefault(dl, []).append((s, k, (c, r, nh)))
        else:
            dl = 0
        edit_delta.append(dl)

    # beam 状态：(atom_edits, bond_edits, 累计分数, 运行电荷和)
    beams = [({}, {}, 0.0, 0)]
    all_states = []
    for _depth in range(max_actions):
        nxt = []
        for (ae, be, sc, cs) in beams:
            for idx, (s, kind, payload) in enumerate(edits):
                if kind == "atom":
                    k, c, r, nh = payload
                    if k in ae:
                        continue
                    nae = dict(ae); nae[k] = (c, r, nh); nbe = be
                else:
                    i, j, o = payload
                    key = (min(i, j), max(i, j))
                    if key in be:
                        continue
                    nae = ae; nbe = dict(be); nbe[key] = (i, j, o)
                nxt.append((nae, nbe, sc + s, cs + edit_delta[idx]))
        if not nxt:
            break
        # 按平均编辑分排序（去累积分数的大Δ偏置，金标小Δ才不被大组合挤出）
        nxt.sort(key=lambda x: -(x[2] / max(len(x[0]) + len(x[1]), 1)))
        beams = _dedup_top(nxt, beam_width)
        all_states.extend(beams)

    # ===== L2：电荷补全——对失衡状态补一个反向电荷编辑凑成 Σ=0 =====
    if charge_balance:
        completed = []
        for (ae, be, sc, cs) in all_states:
            if cs == 0:
                completed.append((ae, be, sc))
            else:
                for (s, k, crn) in charge_by_delta.get(-cs, [])[:3]:
                    if k not in ae:
                        nae = dict(ae); nae[k] = crn
                        completed.append((nae, be, sc + s))
        all_states = completed
    else:
        all_states = [(ae, be, sc) for (ae, be, sc, _cs) in all_states]

    all_states.sort(key=lambda x: -(x[2] / max(len(x[0]) + len(x[1]), 1)))
    cands = []
    seen_delta = set()
    for (ae, be, sc) in all_states:
        # ===== L1：电荷守恒硬预筛（Σ电荷变化≠0 注定非法，apply 前跳过）=====
        csum = sum(c - g_t.atoms[k].charge for k, (c, r, nh) in ae.items())
        if csum != 0:
            continue
        k = _state_key(ae, be)
        if k in seen_delta:
            continue
        seen_delta.add(k)
        atom_edits = [(kk, c, r, nh) for kk, (c, r, nh) in ae.items()]
        bond_edits = list(be.values())
        d = K.assemble_delta(atom_edits, bond_edits)
        c = K.execute_candidate(g_t, d)
        # ===== L1：预算按合法候选计（凑满 max_pool 个合法，而非执行 max_pool 个原始）=====
        if c.valid:
            cands.append(c)
            if len(cands) >= max_pool:
                break
    return K.dedup_candidates(cands)
