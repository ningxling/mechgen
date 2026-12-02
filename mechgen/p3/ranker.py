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

    @staticmethod
    def cand_feats(cands: List[K.CandidateStep], cur_keys: List[str]) -> Dict[str, Any]:
        """预计算候选编辑索引+规模特征+合法掩码（数据相关，模型无关，可入缓存）。"""
        local_key = {k: i for i, k in enumerate(cur_keys)}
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
            valid.append(bool(c.valid))
        return {"edit_idx": idx_lists, "stat": stats, "valid": valid}

    def forward_batched(self, enc_out: Dict[str, Any],
                        feats: List[Dict[str, Any]]) -> List[torch.Tensor]:
        """跨样本一次批打分（②）：concat 候选 + 向量化 pad + 单次 edit_proj/score。

        与 forward 逐样本等价（audit）。feats[s] = cand_feats(cands_s, cur_keys_s)。
        """
        pool = enc_out["pool"]; node_h = enc_out["node_h"]
        nv = enc_out["node_view"]; ns = enc_out["node_sample"]
        dev = pool.device
        S = len(feats)
        cur_pos = torch.where(nv == 0)[0]           # 全局 cur 节点（批节点序）
        cur_samp = ns[cur_pos]
        h_cur = node_h[cur_pos]                      # [Ncur, d]
        # 每样本 cur 起始偏移
        counts = torch.bincount(cur_samp, minlength=S)
        offs = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), counts.cumsum(0)[:-1]])
        nc = [len(f["valid"]) for f in feats]
        total = sum(nc)
        if total == 0:
            return [torch.zeros(0, device=dev) for _ in range(S)]
        # 全局编辑索引（局部索引 + 样本偏移）；offs 一次性转 CPU 避免逐元素 GPU 同步
        offs_cpu = offs.cpu().tolist()
        all_idx = []; lengths = []
        for s, f in enumerate(feats):
            o = offs_cpu[s]
            for idxs in f["edit_idx"]:
                all_idx.extend([i + o for i in idxs])
                lengths.append(len(idxs))
        lengths_t = torch.tensor(lengths, device=dev, dtype=torch.long)
        maxl = int(lengths_t.max().item()) if total else 1
        maxl = max(maxl, 1)
        row = torch.arange(total, device=dev).repeat_interleave(lengths_t)
        cum = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), lengths_t.cumsum(0)[:-1]])
        col = torch.arange(int(lengths_t.sum().item()), device=dev) - cum.repeat_interleave(lengths_t)
        vals = torch.tensor(all_idx, device=dev, dtype=torch.long) if all_idx else torch.zeros(0, dtype=torch.long, device=dev)
        pad = torch.zeros(total, maxl, dtype=torch.long, device=dev)
        msk = torch.zeros(total, maxl, device=dev)
        if vals.numel():
            pad[row, col] = vals; msk[row, col] = 1.0
        gathered = h_cur[pad]
        edit = (gathered * msk.unsqueeze(-1)).sum(1) / msk.sum(1).clamp(min=1).unsqueeze(-1)
        stat = torch.tensor([st for f in feats for st in f["stat"]], dtype=torch.float, device=dev)
        ce = self.edit_proj(torch.cat([edit, stat], dim=-1))
        cand_sample = torch.arange(S, device=dev).repeat_interleave(torch.tensor(nc, device=dev))
        poolb = pool[cand_sample].reshape(total, -1)   # [total, 3*d]
        sc = self.score(torch.cat([poolb, ce], dim=-1)).squeeze(-1)
        vmask = torch.tensor([v for f in feats for v in f["valid"]], device=dev)
        sc = torch.where(vmask, sc, torch.full_like(sc, -1e9))
        out = []; st = 0
        for n in nc:
            out.append(sc[st:st + n]); st += n
        return out
