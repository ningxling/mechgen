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
    def __init__(self, d_model: int = 128, top_pairs: int = 120, n_center: int = 16):
        super().__init__()
        self.center = _mlp(d_model, 1)
        self.charge = _mlp(d_model, len(CHARGE_CLASSES))
        self.radical = _mlp(d_model, len(RADICAL_CLASSES))
        self.bond = _mlp(2 * d_model, len(ORDER_CLASSES))
        self.pair = _mlp(2 * d_model, len(ORDER_CLASSES))
        self.top_pairs = top_pairs
        self.n_center = n_center

    def forward(self, enc_out: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
        h = enc_out["node_h"]; nv = enc_out["node_view"]
        dev = h.device
        ei = torch.as_tensor(batch["edge_index"], dtype=torch.long, device=dev)
        cur = torch.where(nv == 0)[0]
        center_logit = self.center(h[cur]).squeeze(-1)
        out = {
            "cur_idx": cur,
            "center_logit": center_logit,
            "charge_logit": self.charge(h[cur]),
            "radical_logit": self.radical(h[cur]),
        }
        ev = torch.as_tensor(batch.get("edge_view", torch.zeros(ei.shape[1])), dtype=torch.long, device=dev)
        cur_e = torch.where(ev == 0)[0]
        out["bond_edge"] = cur_e
        if cur_e.numel() and ei.shape[1]:
            u, v = ei[0, cur_e], ei[1, cur_e]
            out["bond_logit"] = self.bond(torch.cat([h[u], h[v]], dim=-1))
        else:
            out["bond_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        # top 中心对的成键分数（新键候选）
        np_ = min(self.top_pairs, cur.numel())
        if np_ >= 2:
            tc = torch.topk(center_logit, min(self.n_center, np_)).indices
            pairs = [(int(a), int(b)) for ii, a in enumerate(tc) for b in tc[ii + 1:]]
            pairs = pairs[:self.top_pairs]
            if pairs:
                pu = torch.tensor([cur[a] for a, b in pairs], device=dev)
                pv = torch.tensor([cur[b] for a, b in pairs], device=dev)
                out["pair_local"] = pairs
                out["pair_logit"] = self.pair(torch.cat([h[pu], h[pv]], dim=-1))
            else:
                out["pair_local"] = []; out["pair_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        else:
            out["pair_local"] = []; out["pair_logit"] = torch.zeros(0, len(ORDER_CLASSES), device=dev)
        return out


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


def generate_candidates(prop_out: Dict[str, Any], batch: Dict[str, Any],
                        g_t: C.Graph, cur_keys: List[str],
                        beam_width: int = 32, max_actions: int = 4,
                        top_edits: int = 96, max_pool: int = 128) -> List[K.CandidateStep]:
    """§5.2 beam 多编辑组合：廉价扩展偏序 Δ，只对 top 池执行 apply_checked。"""
    if not cur_keys:
        return []
    edits = _collect_edits(prop_out, batch, g_t, cur_keys, top_edits)
    if not edits:
        return []
    # beam 状态：atom_edits {k:(c,r,nh)}, bond_edits {(i,j):o}, 累计分数
    beams: List[Tuple[Dict, Dict, float]] = [({}, {}, 0.0)]
    all_states: List[Tuple[Dict, Dict, float]] = []
    for _depth in range(max_actions):
        nxt: List[Tuple[Dict, Dict, float]] = []
        for (ae, be, sc) in beams:
            for (s, kind, payload) in edits:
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
                nxt.append((nae, nbe, sc + s))
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[2])
        seen = set(); uniq = []
        for st in nxt:
            k = _state_key(st[0], st[1])
            if k in seen:
                continue
            seen.add(k); uniq.append(st)
            if len(uniq) >= beam_width:
                break
        beams = uniq
        all_states.extend(beams)
    all_states.sort(key=lambda x: -x[2])
    cands = []
    seen_delta = set()
    for (ae, be, sc) in all_states:
        k = _state_key(ae, be)
        if k in seen_delta:
            continue
        seen_delta.add(k)
        atom_edits = [(kk, c, r, nh) for kk, (c, r, nh) in ae.items()]
        bond_edits = list(be.values())
        d = K.assemble_delta(atom_edits, bond_edits)
        cands.append(K.execute_candidate(g_t, d))
        if len(cands) >= max_pool:
            break
    return K.dedup_candidates(cands)
