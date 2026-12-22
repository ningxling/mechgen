# -*- coding: utf-8 -*-
"""
模型：Transformer 编码器 + 四个输出头。

    continue : 继续 / 停                     二分类，条件在「当前图 + 已选 op」
    bond     : score[i][j] = h_iᵀW h_j       稠密双线性，在合法键上 masked softmax
    kind     : CLEAVE / FORM                 二分类，给定 bond
    which    : 电子对归属                    二分类，给定 bond + kind

## 关于 event_type 头

契约 §6.4 的 total_log_prob 第一项是 `log P(event_type | context)`，但 v1 的
事件只有 TRANSITION / INVALID_OR_ABSTAIN，**gold 数据全是 TRANSITION**，
这个头没有负例可学。v0.6 实现上把它**做成确定性的**：解码成功 = TRANSITION，
闸门拒绝或解码失败 = INVALID_OR_ABSTAIN。不引入学不出来的头。

## 只读项目代码，不写项目产物。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_graph_tensor import (N_ELEM, N_NUM_FEAT, FORM, CLEAVE)  # noqa: E402

N_ORDER = 4          # 键级 0..3
N_STEREO = 8         # 立体标记裁剪到 0..7
MAX_OPS = 24         # op 序列长度上限（实测 gold max 17）


class EdgeBias(nn.Module):
    """边特征 → 每头一个注意力偏置（Graphormer 式）。

    偏置张量是 [B, H, N, N] 的 float，N=768 batch 32 时约 604 MB。
    这是当前实现的显存瓶颈；后续可换低秩偏置或只在部分层用。
    """

    def __init__(self, n_heads: int):
        super().__init__()
        self.order_bias = nn.Embedding(N_ORDER, n_heads)
        self.stereo_bias = nn.Embedding(N_STEREO, n_heads)
        nn.init.zeros_(self.order_bias.weight)
        nn.init.zeros_(self.stereo_bias.weight)

    def forward(self, order: torch.Tensor, stereo: torch.Tensor
                ) -> torch.Tensor:
        o = order.clamp(0, N_ORDER - 1).long()
        s = stereo.clamp(0, N_STEREO - 1).long()
        bias = self.order_bias(o) + self.stereo_bias(s)      # [B, N, N, H]
        return bias.permute(0, 3, 1, 2).contiguous()          # [B, H, N, N]


class TransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: Optional[int] = None):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, h: torch.Tensor, bias: torch.Tensor,
                pad_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = h.shape
        x = self.ln1(h)
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)                  # [B, H, N, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.d_head)
        logits = logits + bias
        # padding 掩码
        keep = pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2)      # [B,1,N,N]
        logits = logits.masked_fill(~keep.unsqueeze(1), float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        h = h + self.proj(out)
        h = h + self.ff(self.ln2(h))
        return h


class MechGenEncoder(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 6,
                 n_heads: int = 8, d_edge: int = 32):
        super().__init__()
        self.d_model = d_model
        self.elem_emb = nn.Embedding(N_ELEM, d_model)
        self.num_proj = nn.Sequential(
            nn.Linear(N_NUM_FEAT, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.edge_bias = EdgeBias(n_heads)
        self.layers = nn.ModuleList(
            [TransformerLayer(d_model, n_heads) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, elem: torch.Tensor, num: torch.Tensor,
                order: torch.Tensor, stereo: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        h = self.elem_emb(elem) + self.num_proj(num)
        bias = self.edge_bias(order, stereo)
        for layer in self.layers:
            h = layer(h, bias, valid)
        return self.ln_out(h)


class BondHead(nn.Module):
    """score[i][j] = h_iᵀW h_j（稠密双线性，O13）。

    **必须缩放**（v0.6 踩过的坑）：h 经 LayerNorm 后每维方差约 1，
    双线性内积的标准差约 sqrt(d)（d=256 时约 16）。不缩放的话
    softmax 极度尖锐（实测最小概率 4.3e-29），随机初始化的 bond NLL
    高达 26 而不是期望的 log(合法键数)≈7，而且**采样几乎确定性，池的多样性被摧毁**。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(d_model, d_model))
        nn.init.xavier_uniform_(self.W)
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hw = h @ self.W
        return torch.einsum("bid,bjd->bij", hw, h) * self.scale


class KindWhichHead(nn.Module):
    """给定 bond (i, j) 预测 kind，再给定 kind 预测 which。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.kind = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_model), nn.GELU(),
            nn.Linear(d_model, 2))
        self.which = nn.Sequential(
            nn.Linear(2 * d_model + 1 + 2, d_model), nn.GELU(),
            nn.Linear(d_model, 2))

    @staticmethod
    def _pair_feat(h, i_idx, j_idx, order_ij):
        hi = h[torch.arange(h.shape[0], device=h.device), i_idx]
        hj = h[torch.arange(h.shape[0], device=h.device), j_idx]
        return torch.cat([hi, hj, order_ij.unsqueeze(-1)], dim=-1)

    def kind_logits(self, h, i_idx, j_idx, order_ij):
        f = self._pair_feat(h, i_idx, j_idx, order_ij)
        return self.kind(f)

    def which_logits(self, h, i_idx, j_idx, order_ij, kind):
        f = self._pair_feat(h, i_idx, j_idx, order_ij)
        k = F.one_hot(kind, 2).to(f.dtype)
        return self.which(torch.cat([f, k], dim=-1))


class ContinueHead(nn.Module):
    """继续 / 停。条件在「当前图的池化嵌入 + 已选 op 数」。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model + 2, d_model), nn.GELU(),
            nn.Linear(d_model, 2))

    def forward(self, h: torch.Tensor, valid: torch.Tensor,
                n_ops: torch.Tensor) -> torch.Tensor:
        mask = valid.unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        feat = torch.cat([pooled,
                          (n_ops / MAX_OPS).unsqueeze(-1),
                          (n_ops > 0).to(h.dtype).unsqueeze(-1)], dim=-1)
        return self.mlp(feat)


class MechGenModel(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 6,
                 n_heads: int = 8):
        super().__init__()
        self.encoder = MechGenEncoder(d_model, n_layers, n_heads)
        self.bond_head = BondHead(d_model)
        self.kw_head = KindWhichHead(d_model)
        self.cont_head = ContinueHead(d_model)
        self.d_model = d_model

    def encode(self, elem, num, order, stereo, valid):
        return self.encoder(elem, num, order, stereo, valid)

    def bond_logits(self, h):
        return self.bond_head(h)

    def kind_logits(self, h, i_idx, j_idx, order_ij):
        return self.kw_head.kind_logits(h, i_idx, j_idx, order_ij)

    def which_logits(self, h, i_idx, j_idx, order_ij, kind):
        return self.kw_head.which_logits(h, i_idx, j_idx, order_ij, kind)

    def continue_logits(self, h, valid, n_ops):
        return self.cont_head(h, valid, n_ops)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor,
                       dim: int = -1) -> torch.Tensor:
    """在 mask 为真的位置做 log_softmax，其余置 -inf。全 False 时返回全 -inf。

    **先转 float32 再算**——AMP 下 logits 是 bf16，log_softmax 在 bf16 下
    数值不稳（-inf 掩码 + 大量元素）。损失必须在 fp32 上算。
    """
    neg = torch.full_like(logits, float("-inf"))
    x = torch.where(mask, logits.float(), neg.float())
    out = torch.log_softmax(x, dim=dim)
    return torch.where(mask, out, neg.float())
