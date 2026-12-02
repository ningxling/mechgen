# -*- coding: utf-8 -*-
"""P3 排序器：完整候选 Δ 联合评分（规范§6.1）。

score = MLP( pool(G_t) + pool(G_0) + pool(G_target) + candidate_embedding )。
candidate_embedding 来自被修改节点/边的编码 + Δ 规模特征。
只对执行通过的合法候选评分；非法候选不给可学标签。
"""
from __future__ import annotations
from typing import Any, Dict, List

import torch
import torch.nn as nn
import mechgen.core as C
from mechgen.p3 import candidate as K


class Ranker(nn.Module):
    def __init__(self, d_model: int = 128, n_stat: int = 6, d_score: int = None):
        super().__init__()
        d_score = d_score or max(256, 2 * d_model)  # 随 d_model 成比例（小模型保持 256）
        self.edit_proj = nn.Sequential(nn.Linear(d_model + n_stat, d_model), nn.ReLU(),
                                       nn.Linear(d_model, d_model))
        self.score = nn.Sequential(nn.Linear(4 * d_model, d_score), nn.ReLU(),
                                   nn.Linear(d_score, 1))
        self.d_model = d_model
        self.d_score = d_score

    def candidate_embed(self, delta: C.Delta, node_h: torch.Tensor,
                        cur_keys: List[str], key_to_idx: Dict[str, int]) -> torch.Tensor:
        dev = node_h.device
        # 被修改原子编码均值
        idxs = [key_to_idx[k] for (k, *_r) in delta.atom_changes if k in key_to_idx]
        for (i, j, _o) in delta.bond_changes:
            if i in key_to_idx:
                idxs.append(key_to_idx[i])
            if j in key_to_idx:
                idxs.append(key_to_idx[j])
        if idxs:
            edit = node_h[idxs].mean(0)
        else:
            edit = torch.zeros(self.d_model, device=dev)
        na, nb = delta.size()
        stat = torch.tensor([na, nb, na + nb,
                             len(delta.added_atoms), len(delta.removed_atoms),
                             float(bool(delta.stereo_changes))], dtype=torch.float, device=dev)
        return self.edit_proj(torch.cat([edit, stat]))

    def forward(self, enc_out: Dict[str, Any], candidates: List[List[K.CandidateStep]],
                cur_keys_per_sample: List[List[str]]) -> List[torch.Tensor]:
        pool = enc_out["pool"]; node_h = enc_out["node_h"]
        nv = enc_out["node_view"]; ns = enc_out["node_sample"]
        scores = []
        for s, cands in enumerate(candidates):
            if not cands:
                scores.append(torch.zeros(0, device=pool.device)); continue
            cur_idx = torch.where((nv == 0) & (ns == s))[0]
            ck = cur_keys_per_sample[s]
            h_cur = node_h[cur_idx]
            local_key = {k: i for i, k in enumerate(ck)}
            # 向量化：收集每候选的被修改节点索引 + 规模特征，一次 MLP 批打分
            idx_lists = []; stats = []; valid = []
            for c in cands:
                idxs = [local_key[k] for (k, *_r) in c.delta.atom_changes if k in local_key]
                for (i, j, _o) in c.delta.bond_changes:
                    if i in local_key:
                        idxs.append(local_key[i])
                    if j in local_key:
                        idxs.append(local_key[j])
                idx_lists.append(idxs)
                na, nb = c.delta.size()
                stats.append([na, nb, na + nb, len(c.delta.added_atoms),
                              len(c.delta.removed_atoms), float(bool(c.delta.stereo_changes))])
                valid.append(c.valid)
            n = len(cands); maxl = max((len(x) for x in idx_lists), default=1) or 1
            pad = torch.zeros(n, maxl, dtype=torch.long, device=pool.device)
            msk = torch.zeros(n, maxl, device=pool.device)
            for i, idxs in enumerate(idx_lists):
                if idxs:
                    pad[i, :len(idxs)] = torch.tensor(idxs, device=pool.device)
                    msk[i, :len(idxs)] = 1.0
            gathered = h_cur[pad]
            edit = (gathered * msk.unsqueeze(-1)).sum(1) / msk.sum(1).clamp(min=1).unsqueeze(-1)
            stat = torch.tensor(stats, dtype=torch.float, device=pool.device)
            ce = self.edit_proj(torch.cat([edit, stat], dim=-1))
            pt, p0, ptgt = pool[s, 0], pool[s, 1], pool[s, 2]
            poolb = torch.cat([pt, p0, ptgt]).unsqueeze(0).expand(n, -1)
            sc = self.score(torch.cat([poolb, ce], dim=-1)).squeeze(-1)
            vmask = torch.tensor(valid, device=pool.device)
            sc = torch.where(vmask, sc, torch.full_like(sc, -1e9))
            scores.append(sc)
        return scores
