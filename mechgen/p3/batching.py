# -*- coding: utf-8 -*-
"""P3 ragged 批处理：三视图（current/initial/target）拼接 + 角色/对应 + 标签隔离。

规范：模型规范§3.1（ragged 指针）、§1.3（禁止输入信息）、输入规范§1.2/§1.3。
核心不变量：
  - gold Δ / gold 下一状态绝不进入输入张量（T5 无泄漏）；
  - map_id 只作 correspondence relation，不作化学键、不作数值特征（F2/T2）；
  - 训练样本默认 kind=original（用户决策1：bridge 首版排除）；
  - ragged 拼接用 sample/view 指针，不 padding 到固定大原子数。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import mechgen.core as C
from mechgen.p3 import features as F

ROLE_CURRENT, ROLE_INITIAL, ROLE_TARGET, ROLE_CONDITION = 0, 1, 2, 3
VIEW_CURRENT, VIEW_INITIAL, VIEW_TARGET = 0, 1, 2


@dataclass
class StepSample:
    chain_id: str
    step: int
    kind: str
    inputs: Dict[str, Any]                 # 模型可见张量（无 gold）
    gold_delta: Optional[C.Delta] = None   # 标签，绝不进 inputs
    gold_next: Optional[C.Graph] = None    # 标签
    terminal_label: bool = False


def _correspondence(g_a: C.Graph, keys_a: List[str],
                    g_b: C.Graph, keys_b: List[str]) -> np.ndarray:
    """map_id 对应关系（a 视图 idx, b 视图 idx）；无 map(0) 不配对。"""
    map_b = {}
    for j, k in enumerate(keys_b):
        mid = g_b.atoms[k].map_id
        if mid:
            map_b.setdefault(mid, j)
    pairs = []
    for i, k in enumerate(keys_a):
        mid = g_a.atoms[k].map_id
        if mid and mid in map_b:
            pairs.append((i, map_b[mid]))
    return np.array(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)


def encode_step(g_t: C.Graph, g_0: C.Graph, g_target: C.Graph,
                conditions: Optional[Dict[str, Any]],
                vocab: F.FeatureVocab) -> Dict[str, Any]:
    """三视图 → 拼接节点/边张量 + 角色/视图/对应 + 条件。gold 不参与。"""
    views = [(g_t, ROLE_CURRENT, VIEW_CURRENT),
             (g_0, ROLE_INITIAL, VIEW_INITIAL),
             (g_target, ROLE_TARGET, VIEW_TARGET)]
    cat_list, num_list, mask_list = [], [], []
    role_list, view_list = [], []
    ei_list, ej_list, ecat_list, eview_list = [], [], [], []
    cores = []
    offset = 0
    view_keys = []
    for g, role, view in views:
        t = F.graph_to_tensors(g, vocab)
        n = t["node_x_cat"].shape[0]
        cat_list.append(t["node_x_cat"]); num_list.append(t["node_x_num"])
        mask_list.append(t["node_num_mask"])
        role_list.append(np.full(n, role, dtype=np.int64))
        view_list.append(np.full(n, view, dtype=np.int64))
        ei = t["edge_index"]
        if ei.shape[1]:
            ei_list.append(ei[0] + offset); ej_list.append(ei[1] + offset)
            ecat_list.append(t["edge_x_cat"])
            eview_list.append(np.full(ei.shape[1], view, dtype=np.int64))
        cores.append(t["core"])
        view_keys.append(t["core"]["keys"])
        offset += n

    node_x_cat = np.concatenate(cat_list, axis=0)
    node_x_num = np.concatenate(num_list, axis=0)
    node_num_mask = np.concatenate(mask_list, axis=0)
    node_role = np.concatenate(role_list)
    node_view = np.concatenate(view_list)
    edge_index = (np.array([np.concatenate(ei_list), np.concatenate(ej_list)], dtype=np.int64)
                  if ei_list else np.zeros((2, 0), dtype=np.int64))
    edge_x_cat = np.concatenate(ecat_list, axis=0) if ecat_list else np.zeros((0, len(F.EDGE_CAT_FIELDS)), dtype=np.int64)
    edge_view = np.concatenate(eview_list) if eview_list else np.zeros(0, dtype=np.int64)

    # correspondence：current↔target（视图内 idx）
    corr_ct = _correspondence(g_t, view_keys[0], g_target, view_keys[2])
    cond = F.condition_tensors(conditions)
    return {
        "node_x_cat": node_x_cat, "node_x_num": node_x_num,
        "node_num_mask": node_num_mask, "node_role": node_role, "node_view": node_view,
        "edge_index": edge_index, "edge_x_cat": edge_x_cat, "edge_view": edge_view,
        "corr_current_target": corr_ct,
        "condition_mask": cond["condition_mask"],
        "condition_availability": cond["condition_availability"],
        "view_sizes": [len(k) for k in view_keys],
        "cores": cores,
    }


def collate(samples: List[StepSample]) -> Dict[str, Any]:
    """ragged 批拼接：node_sample/edge_sample 指针，不 padding。"""
    cat, num, mask, role, view, sample_id = [], [], [], [], [], []
    ei, ej, ecat, eview, esample = [], [], [], [], []
    node_ptr, edge_ptr = [0], [0]
    corr_batch = []
    for s, samp in enumerate(samples):
        t = samp.inputs
        n = t["node_x_cat"].shape[0]
        cat.append(t["node_x_cat"]); num.append(t["node_x_num"]); mask.append(t["node_num_mask"])
        role.append(t["node_role"]); view.append(t["node_view"])
        sample_id.append(np.full(n, s, dtype=np.int64))
        e = t["edge_index"]
        if e.shape[1]:
            ei.append(e[0] + node_ptr[-1]); ej.append(e[1] + node_ptr[-1])
            ecat.append(t["edge_x_cat"]); eview.append(t["edge_view"])
            esample.append(np.full(e.shape[1], s, dtype=np.int64))
        # correspondence 偏移到批节点索引
        c = t["corr_current_target"]
        if c.shape[0]:
            off_cur = node_ptr[-1]
            off_tgt = node_ptr[-1] + t["view_sizes"][0] + t["view_sizes"][1]
            corr_batch.append(np.stack([c[:, 0] + off_cur, c[:, 1] + off_tgt], axis=1))
        node_ptr.append(node_ptr[-1] + n)
        edge_ptr.append(edge_ptr[-1] + e.shape[1])
    return {
        "node_x_cat": np.concatenate(cat), "node_x_num": np.concatenate(num),
        "node_num_mask": np.concatenate(mask), "node_role": np.concatenate(role),
        "node_view": np.concatenate(view), "node_sample": np.concatenate(sample_id),
        "edge_index": (np.array([np.concatenate(ei), np.concatenate(ej)]) if ei else np.zeros((2, 0), dtype=np.int64)),
        "edge_x_cat": np.concatenate(ecat) if ecat else np.zeros((0, len(F.EDGE_CAT_FIELDS)), dtype=np.int64),
        "edge_view": np.concatenate(eview) if eview else np.zeros(0, dtype=np.int64),
        "edge_sample": np.concatenate(esample) if esample else np.zeros(0, dtype=np.int64),
        "node_ptr": np.array(node_ptr), "edge_ptr": np.array(edge_ptr),
        "corr_current_target": np.concatenate(corr_batch) if corr_batch else np.zeros((0, 2), dtype=np.int64),
        "batch_size": len(samples),
        "kinds": [s.kind for s in samples],
    }


def make_sample(chain_id: str, step: int, kind: str,
                g_t: C.Graph, g_0: C.Graph, g_target: C.Graph,
                conditions: Optional[Dict[str, Any]], vocab: F.FeatureVocab,
                gold_delta: Optional[C.Delta] = None,
                gold_next: Optional[C.Graph] = None,
                terminal_label: bool = False) -> StepSample:
    inputs = encode_step(g_t, g_0, g_target, conditions, vocab)
    return StepSample(chain_id=chain_id, step=step, kind=kind, inputs=inputs,
                      gold_delta=gold_delta, gold_next=gold_next,
                      terminal_label=terminal_label)
