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
    def __init__(self, d_model: int = 128, n_stat: int = 6):
        super().__init__()
        self.edit_proj = nn.Sequential(nn.Linear(d_model + n_stat, d_model), nn.ReLU(),
                                       nn.Linear(d_model, d_model))
        self.score = nn.Sequential(nn.Linear(4 * d_model, 256), nn.ReLU(),
                                   nn.Linear(256, 1))
        self.d_model = d_model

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
            cur_idx = torch.where((nv == 0) & (ns == s))[0]
            # 当前视图节点 h（按 cur_keys 顺序）
            ck = cur_keys_per_sample[s]
            key_to_idx = {k: int(cur_idx[i]) for i, k in enumerate(ck)}
            h_cur = node_h[cur_idx]
            local_key = {k: i for i, k in enumerate(ck)}
            pt, p0, ptgt = pool[s, 0], pool[s, 1], pool[s, 2]
            cs = []
            for c in cands:
                if not c.valid:
                    cs.append(torch.tensor(-1e9, device=pool.device))
                    continue
                ce = self.candidate_embed(c.delta, h_cur, ck, local_key)
                cs.append(self.score(torch.cat([pt, p0, ptgt, ce])).squeeze(-1))
            scores.append(torch.stack(cs) if cs else torch.zeros(0, device=pool.device))
        return scores
