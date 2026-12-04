# -*- coding: utf-8 -*-
"""P3 编码器：共享化学图编码 + 角色区分 + 局部消息传递 + target→current 交叉注意力。

规范§2.1/§4：d_field=16, d_num=16, d_model=128, 4 层消息传递, 1 层交叉注意力 4 heads。
三视图（current/initial/target）共享同一基础编码器；角色/视图用 embedding 区分。
correspondence 作独立关系（非化学键）：仅当 use_correspondence=True 时由 CorrFusion 读取
`corr_current_target`；默认 False 时（含已有全部 checkpoint）模型**不使用**原子对应。
派生数值用 mask，失败不变 0。
"""
from __future__ import annotations
from typing import Any, Dict, List

import torch
import torch.nn as nn
from mechgen.p3 import features as F


class AtomEmbed(nn.Module):
    def __init__(self, vocab: F.FeatureVocab, n_num: int,
                 d_field: int = 16, d_num: int = 16, d_model: int = 128):
        super().__init__()
        self.fields = F.ATOM_CAT_FIELDS
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(len(vocab.maps[f]) + 1, d_field) for f in self.fields])
        self.num_proj = nn.Linear(n_num, d_num)
        self.role_embed = nn.Embedding(4, d_field)
        self.view_embed = nn.Embedding(3, d_field)
        total = len(self.fields) * d_field + d_num + 2 * d_field
        self.proj = nn.Linear(total, d_model)

    def forward(self, node_x_cat, node_x_num, node_num_mask, node_role, node_view):
        cats = [emb(node_x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)]
        num = self.num_proj(node_x_num * node_num_mask.float())
        role = self.role_embed(node_role)
        view = self.view_embed(node_view)
        x = torch.cat(cats + [num, role, view], dim=-1)
        return self.proj(x)


class EdgeEmbed(nn.Module):
    def __init__(self, d_field: int = 16, d_model: int = 128):
        super().__init__()
        # order(0..3+aromatic), conjugated, ring, stereo, aromatic → 各 embedding
        self.order = nn.Embedding(8, d_field)
        self.conj = nn.Embedding(2, d_field)
        self.ring = nn.Embedding(2, d_field)
        self.stereo = nn.Embedding(8, d_field)
        self.arom = nn.Embedding(2, d_field)
        self.proj = nn.Linear(5 * d_field, d_model)

    def forward(self, edge_x_cat):
        if edge_x_cat.shape[0] == 0:
            return torch.zeros(0, self.proj.out_features)
        x = torch.cat([self.order(edge_x_cat[:, 0].clamp(0, 7)),
                       self.conj(edge_x_cat[:, 1].clamp(0, 1)),
                       self.ring(edge_x_cat[:, 2].clamp(0, 1)),
                       self.stereo(edge_x_cat[:, 3].clamp(0, 7)),
                       self.arom(edge_x_cat[:, 4].clamp(0, 1))], dim=-1)
        return self.proj(x)


class MPLayer(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU(),
                                 nn.Linear(d_model, d_model))
        self.upd = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU(),
                                 nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, edge_index, e):
        if edge_index.shape[1] == 0:
            return h
        u, v = edge_index[0], edge_index[1]
        # 无向边存一次 → 双向消息
        ur = torch.cat([u, v]); vr = torch.cat([v, u])
        er = torch.cat([e, e], dim=0)
        m = self.msg(torch.cat([h[ur], er], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, vr, m)
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class TargetCrossAttn(nn.Module):
    def __init__(self, d_model: int = 128, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, node_view, node_sample, batch_size):
        out = h.clone()
        for s in range(batch_size):
            cur = torch.where((node_view == 0) & (node_sample == s))[0]
            tgt = torch.where((node_view == 2) & (node_sample == s))[0]
            if cur.numel() == 0 or tgt.numel() == 0:
                continue
            q = h[cur].unsqueeze(0); kv = h[tgt].unsqueeze(0)
            a, _ = self.attn(q, kv, kv, need_weights=False)
            out[cur] = self.norm(h[cur] + a.squeeze(0))
        return out


class CorrFusion(nn.Module):
    """把 current 原子与其 map_id 对应的 target 原子表示融合（可选）。

    背景：batching.encode_step 早已算出 `corr_current_target`，但旧 Encoder 从未读取。
    TargetCrossAttn 对 target 原子没有任何位置/身份信息，对 current 原子而言 target
    只是「一袋原子」——模型无法知道某个 current 原子在产物里变成了谁。
    这里对每个有对应的 current 原子做 h_c ← LN(h_c + MLP([h_c, h_t, h_t - h_c]))。
    """

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU(),
                                 nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, corr):
        if corr is None or len(corr) == 0:
            return h
        corr = torch.as_tensor(corr, dtype=torch.long, device=h.device)
        ci, ti = corr[:, 0], corr[:, 1]
        hc, ht = h[ci], h[ti]
        out = h.clone()
        out[ci] = self.norm(hc + self.mlp(torch.cat([hc, ht, ht - hc], dim=-1)))
        return out


class Encoder(nn.Module):
    def __init__(self, vocab: F.FeatureVocab, n_num: int = None,
                 d_model: int = 128, n_layers: int = 4, heads: int = 4, dropout: float = 0.1,
                 d_field: int = 16, use_correspondence: bool = False):
        super().__init__()
        # 默认 False：与已有 checkpoint 的参数与输出逐位一致；True 需从头或 warm-start 重训
        self.use_correspondence = use_correspondence
        self.corr = CorrFusion(d_model) if use_correspondence else None
        n_num = n_num or len(F.ATOM_NUM_FIELDS)
        self.atom_embed = AtomEmbed(vocab, n_num, d_field=d_field, d_model=d_model)
        self.edge_embed = EdgeEmbed(d_field=d_field, d_model=d_model)
        self.layers = nn.ModuleList([MPLayer(d_model) for _ in range(n_layers)])
        self.cross = TargetCrossAttn(d_model, heads, dropout)
        self.d_model = d_model
        self.d_field = d_field

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        dev = next(self.parameters()).device
        nc = torch.as_tensor(batch["node_x_cat"], dtype=torch.long, device=dev)
        nn_ = torch.as_tensor(batch["node_x_num"], dtype=torch.float, device=dev)
        nm = torch.as_tensor(batch["node_num_mask"], dtype=torch.bool, device=dev)
        nr = torch.as_tensor(batch["node_role"], dtype=torch.long, device=dev)
        nv = torch.as_tensor(batch["node_view"], dtype=torch.long, device=dev)
        ns = torch.as_tensor(batch["node_sample"], dtype=torch.long, device=dev)
        ei = torch.as_tensor(batch["edge_index"], dtype=torch.long, device=dev)
        ec = torch.as_tensor(batch["edge_x_cat"], dtype=torch.long, device=dev)
        h = self.atom_embed(nc, nn_, nm, nr, nv)
        e = self.edge_embed(ec)
        for layer in self.layers:
            h = layer(h, ei, e)
        h = self.cross(h, nv, ns, batch["batch_size"])
        if self.corr is not None:
            h = self.corr(h, batch.get("corr_current_target"))
        # 每样本每视图均值池化
        pools = []
        for s in range(batch["batch_size"]):
            for view in (0, 1, 2):
                idx = torch.where((nv == view) & (ns == s))[0]
                pools.append(h[idx].mean(0) if idx.numel() else torch.zeros(self.d_model, device=dev))
        pool = torch.stack(pools).view(batch["batch_size"], 3, self.d_model)
        return {"node_h": h, "pool": pool, "node_view": nv, "node_sample": ns}
