# -*- coding: utf-8 -*-
"""CoverageRanker：复用 P3 Ranker 的完整 Δ 排序，并增加 prefix 集合头。

边界：gold 只作为损失标签；prefix 子集只用于打分，绝不当作已合法化的中间态。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations
import hashlib
import random
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as Fn

import mechgen.core as C
from mechgen.p3 import candidate as K
from mechgen.p3.ranker import Ranker
from mechgen.p2.schema import dict_to_delta, dict_to_graph


PREFIX_FEATURE_NAMES = (
    "charge_sum", "abs_charge_sum", "new_bond_count", "positive_charge_changes",
    "negative_charge_changes", "depth_over_8", "eos_flag", "atom_and_bond",
    "atom_over_bond", "new_bond_over_bond", "charge_changed_atoms",
    "radical_changed_atoms", "existing_bond_deleted", "new_bond_formed",
)
MAX_ACTIONS = 8


class CoverageRanker(nn.Module):
    """在现有 Ranker 上增加 14 维 prefix 特征头，不重写 Encoder/Ranker。"""

    def __init__(self, ranker: Ranker):
        super().__init__()
        self.d_model = int(ranker.d_model)
        self.d_score = int(ranker.d_score)
        # 共享 edit_proj，并保留旧 score 作冻结参考；两种 eos 实际都由下方新头评分。
        self.edit_proj = ranker.edit_proj
        self.score = ranker.score
        self.prefix_score = deepcopy(ranker.score)
        old = self.prefix_score[0]
        if not isinstance(old, nn.Linear) or old.in_features != 4 * self.d_model:
            raise ValueError("Ranker.score 首层必须是 Linear(4*d_model, d_score)")
        new = nn.Linear(4 * self.d_model + len(PREFIX_FEATURE_NAMES),
                        old.out_features, bias=old.bias is not None)
        new = new.to(device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :4 * self.d_model].copy_(old.weight)
            # 新增列显式为 0，不依赖上方 zero_ 之外的初始化偶然性。
            new.weight[:, 4 * self.d_model:].zero_()
            if old.bias is not None:
                new.bias.copy_(old.bias)
        self.prefix_score[0] = new
        # scale=1、新列=0：加载严格等价，且新列能直接收到features梯度，规避双零鞍点。
        # resume/init_weights 仍由 load_state_dict 恢复checkpoint显式保存值，绝不在此覆盖。
        self.feature_scale = nn.Parameter(torch.ones(
            (), device=old.weight.device, dtype=old.weight.dtype))

    def candidate_embed(self, delta: C.Delta, node_h: torch.Tensor,
                        cur_keys: List[str], key_to_idx: Dict[str, int]) -> torch.Tensor:
        # 明确调用既有实现，避免维护第二份编辑 embedding 逻辑。
        return Ranker.candidate_embed(self, delta, node_h, cur_keys, key_to_idx)

    def _check_enc_out(self, enc_out: Dict[str, Any]) -> None:
        for key in ("node_h", "pool", "node_view", "node_sample"):
            if key not in enc_out:
                raise KeyError(f"enc_out 缺少 {key}")
        for key in ("node_h", "pool"):
            x = enc_out[key]
            if not isinstance(x, torch.Tensor) or not torch.isfinite(x).all():
                raise ValueError(f"enc_out[{key}] 含 NaN/Inf 或非张量")

    def score_many(self, enc_out: Dict[str, Any], items: List[Dict[str, Any]]) -> torch.Tensor:
        """统一 [M] 打分；sample 同时选择 current 节点、pool 和局部 key 映射。"""
        self._check_enc_out(enc_out)
        node_h = enc_out["node_h"]
        pool = enc_out["pool"]
        nv = enc_out["node_view"]
        ns = enc_out["node_sample"]
        if not items:
            return node_h.new_zeros((0,))
        out = []
        for pos, item in enumerate(items):
            missing = {"sample", "delta", "g_t", "cur_keys", "eos"} - set(item)
            if missing:
                raise KeyError(f"items[{pos}] 缺少 {sorted(missing)}")
            s = item["sample"]
            if not isinstance(s, int) or isinstance(s, bool) or not (0 <= s < pool.shape[0]):
                raise ValueError(f"items[{pos}].sample 非法: {s!r}")
            delta = item["delta"]
            g_t = item["g_t"]
            cur_keys = item["cur_keys"]
            if not isinstance(delta, C.Delta) or not isinstance(g_t, C.Graph):
                raise TypeError(f"items[{pos}] delta/g_t 类型错误")
            if not isinstance(cur_keys, list) or len(set(cur_keys)) != len(cur_keys):
                raise ValueError(f"items[{pos}].cur_keys 必须是去重 list[str]")
            if set(cur_keys) != set(g_t.atoms):
                raise ValueError(f"items[{pos}] cur_keys 与 g_t 原子集合不一致")
            cur_idx = torch.where((nv == 0) & (ns == s))[0]
            h_cur = node_h[cur_idx]
            if h_cur.shape[0] != len(cur_keys):
                raise ValueError(
                    f"样本{s} current 节点数{h_cur.shape[0]} != cur_keys {len(cur_keys)}"
                    "；拒绝跨样本推断 key→index")
            local_key = {k: i for i, k in enumerate(cur_keys)}
            ce = self.candidate_embed(delta, h_cur, cur_keys, local_key)
            pools = pool[s].reshape(-1)
            if pools.numel() != 3 * self.d_model:
                raise ValueError(f"pool[{s}] 不是三视图 3*d_model")
            feat = prefix_features(g_t, delta, bool(item["eos"]),
                                   device=node_h.device, dtype=node_h.dtype)
            if not torch.isfinite(feat).all():
                raise ValueError(f"items[{pos}] prefix features 含 NaN/Inf")
            scaled = self.feature_scale * feat
            # 完整 Δ 与 prefix 共用可学习新头；eos 仅通过第7维feature区分。
            # feature_scale=1 + 新列=0 时与旧 score 数值等价，两种loss都能训练新列。
            x = torch.cat([pools, ce, scaled])
            sc = self.prefix_score(x).squeeze(-1)
            if sc.numel() != 1 or not torch.isfinite(sc).all():
                raise ValueError(f"items[{pos}] 模型分数不是有限标量")
            out.append(sc)
        return torch.stack(out).reshape(-1)


def prefix_feature_values(g_t: C.Graph, delta: C.Delta, eos: bool,
                          max_actions: int = MAX_ACTIONS) -> List[float]:
    """严格按规范顺序计算 14 维；只读 g_t/delta/eos，无 gold_next 参数。"""
    if max_actions <= 0:
        raise ValueError("max_actions 必须 >0")
    charge_deltas: List[float] = []
    radical_changes = 0
    for key, new_charge, new_radicals, _new_nh in delta.atom_changes:
        atom = g_t.atoms.get(key)
        if atom is None:
            # score_many 会在模型输入前检查其它结构；这里不能为缺失引用编造旧值。
            raise ValueError(f"atom change 引用不存在原子: {key}")
        charge_deltas.append(float(new_charge - atom.charge))
        radical_changes += int(new_radicals != atom.radicals)
    na, nb = delta.size()
    new_bonds = 0
    deleted = 0
    for i, j, order in delta.bond_changes:
        if i not in g_t.atoms or j not in g_t.atoms:
            raise ValueError(f"bond change 引用不存在原子: {(i, j)}")
        pair = tuple(sorted((i, j)))
        old = g_t.bonds.get(pair, 0)
        if old == 0 and order > 0:
            new_bonds += 1
        if old != 0 and order == 0:
            deleted += 1
    values = [
        float(sum(charge_deltas)),
        float(sum(abs(x) for x in charge_deltas)),
        float(new_bonds),
        float(sum(x > 0 for x in charge_deltas)),
        float(sum(x < 0 for x in charge_deltas)),
        float(na + nb) / float(max_actions),
        float(bool(eos)),
        float(na > 0 and nb > 0),
        float(na) / float(nb) if nb else 0.0,
        float(new_bonds) / float(nb) if nb else 0.0,
        float(sum(x != 0 for x in charge_deltas)),
        float(radical_changes),
        float(deleted > 0),
        float(new_bonds > 0),
    ]
    if len(values) != 14 or not all(torch.isfinite(torch.tensor(v)) for v in values):
        raise ValueError("prefix feature 构造失败（维度/有限性）")
    return values


def prefix_features(g_t: C.Graph, delta: C.Delta, eos: bool,
                    max_actions: int = MAX_ACTIONS, *, device=None, dtype=None) -> torch.Tensor:
    return torch.tensor(prefix_feature_values(g_t, delta, eos, max_actions),
                        device=device, dtype=dtype or torch.float32)


def validate_delta(g_t: C.Graph, delta: C.Delta, max_actions: int = MAX_ACTIONS,
                   require_nonempty: bool = True) -> List[str]:
    """返回显式跳过原因；不将 unsupported/坏引用强行合法化。"""
    problems: List[str] = []
    problems.extend("unsupported:" + x for x in K.unsupported_actions(delta))
    na, nb = delta.size()
    if na + nb > max_actions:
        problems.append(f"too_many_edits:{na + nb}>{max_actions}")
    if require_nonempty and na + nb == 0:
        problems.append("empty_delta")
    seen_atoms = set()
    for key, _charge, _radical, _nh in delta.atom_changes:
        if key not in g_t.atoms:
            problems.append(f"missing_atom:{key}")
        if key in seen_atoms:
            problems.append(f"duplicate_atom:{key}")
        seen_atoms.add(key)
    seen_bonds = set()
    for i, j, order in delta.bond_changes:
        if i not in g_t.atoms:
            problems.append(f"missing_atom:{i}")
        if j not in g_t.atoms:
            problems.append(f"missing_atom:{j}")
        pair = tuple(sorted((i, j)))
        if pair in seen_bonds:
            problems.append(f"duplicate_bond:{pair}")
        seen_bonds.add(pair)
        if order not in (0, 1, 2, 3):
            problems.append(f"invalid_bond_order:{pair}:{order}")
        old = g_t.bonds.get(pair, 0)
        if old == 0 and order == 0:
            problems.append(f"missing_bond:{pair}")
    return problems


def nonempty_subsets(delta: C.Delta, include_full: bool = True) -> Iterable[C.Delta]:
    """dataclasses.replace 浅拷贝构造子集，原 Delta 及其 action list 不被突变。"""
    atoms = sorted(delta.atom_changes)
    bonds = sorted((min(i, j), max(i, j), o) for i, j, o in delta.bond_changes)
    total = len(atoms) + len(bonds)
    if total > MAX_ACTIONS:
        raise ValueError(f"子集枚举拒绝 >8 编辑: {total}")
    for k in range(1, total + 1):
        if k == total and not include_full:
            continue
        for atom_idx in combinations(range(len(atoms)), k):
            # 先枚举纯 atom，再由下方通用 index 组合覆盖混合子集。
            if k > len(atoms):
                break
            yield replace(delta, atom_changes=[atoms[i] for i in atom_idx], bond_changes=[])
        # 通用组合用整数 bitmask 之外的方式很容易重复；统一在下方生成唯一组合。
        # 纯 atom 已生成，这里只生成含 bond 或 bond-only 的集合。
        for bond_count in range(1, min(k, len(bonds)) + 1):
            atom_count = k - bond_count
            if atom_count > len(atoms):
                continue
            for ai in combinations(range(len(atoms)), atom_count):
                for bi in combinations(range(len(bonds)), bond_count):
                    yield replace(delta,
                                  atom_changes=[atoms[i] for i in ai],
                                  bond_changes=[bonds[i] for i in bi])


def subset_delta(delta: C.Delta, atom_indices: Sequence[int] = (),
                 bond_indices: Sequence[int] = ()) -> C.Delta:
    """显式索引子集 API；用于审计 replace 保留字段与非空约束。"""
    if not atom_indices and not bond_indices:
        raise ValueError("prefix 子集不能为空")
    return replace(delta,
                   atom_changes=[delta.atom_changes[i] for i in atom_indices],
                   bond_changes=[delta.bond_changes[i] for i in bond_indices])


def _stable_seed(chain_id: str, step: int, seed: int) -> int:
    raw = f"coverage-prefix\0{chain_id}\0{int(step)}\0{int(seed)}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


@dataclass
class PrefixPair:
    positive: C.Delta
    negative: C.Delta
    k: int
    negative_source: int


@dataclass
class PreparedSample:
    sample: int
    g_t: C.Graph
    cur_keys: List[str]
    gold_delta: C.Delta
    full_negatives: List[K.CandidateStep]
    prefix_pairs: List[PrefixPair]
    skipped: Dict[str, int]
    usable: bool = True


def build_prefix_pairs(gold_delta: C.Delta, negatives: List[K.CandidateStep],
                       chain_id: str, step: int, seed: int,
                       max_pairs: int = 32) -> Tuple[List[PrefixPair], Dict[str, int]]:
    """同 k 配对；负子集与任何 gold 子集规范键相同都排除，不拿全长凑数。"""
    skipped: Counter = Counter()
    positives = list(nonempty_subsets(gold_delta, include_full=True))
    gold_keys = {K.canonical_delta_key(x) for x in positives}
    by_k: Dict[int, List[Tuple[Tuple, C.Delta, int]]] = {}
    seen_neg = set()
    for source, cand in enumerate(negatives):
        for sub in nonempty_subsets(cand.delta, include_full=True):
            key = K.canonical_delta_key(sub)
            if key in gold_keys:
                skipped["prefix_negative_gold_subset_excluded"] += 1
                continue
            if key in seen_neg:
                skipped["prefix_negative_duplicate_excluded"] += 1
                continue
            seen_neg.add(key)
            k = sum(sub.size())
            by_k.setdefault(k, []).append((key, sub, source))
    rng = random.Random(_stable_seed(chain_id, step, seed))
    rng.shuffle(positives)
    pairs: List[PrefixPair] = []
    for pos in positives:
        if max_pairs and len(pairs) >= max_pairs:
            skipped["prefix_pair_cap"] += 1
            continue
        k = sum(pos.size())
        pkey = K.canonical_delta_key(pos)
        eligible = [x for x in by_k.get(k, []) if x[0] != pkey]
        if not eligible:
            skipped["prefix_no_same_k_negative"] += 1
            continue
        nkey, neg, source = eligible[rng.randrange(len(eligible))]
        if nkey in gold_keys or nkey == pkey or sum(neg.size()) != k:
            skipped["prefix_internal_reject"] += 1
            continue
        pairs.append(PrefixPair(pos, neg, k, source))
    return pairs, dict(skipped)


def model_view_from_cache(rec: Dict[str, Any]) -> Dict[str, Any]:
    """白名单生成视图；gold_delta/gold_next(_sig) 只由 labels_from_cache 提供。"""
    return {
        "chain_id": rec["chain_id"], "step": int(rec["step"]),
        "kind": rec.get("kind", "original"), "inputs": rec["inputs"],
        "g_t": dict_to_graph(rec["g_t"]),
        "cur_keys": list(rec["inputs"]["cores"][0]["keys"]),
        "candidates": rec["candidates"],
    }


def labels_from_cache(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {"gold_delta": dict_to_delta(rec["gold_delta"]),
            "gold_next_sig": rec.get("gold_next_sig")}


def rebuild_cached_candidates(g_t: C.Graph, cached: Sequence[Tuple[Dict, bool, Optional[str]]],
                              max_actions: int = MAX_ACTIONS
                              ) -> Tuple[List[K.CandidateStep], Dict[str, int]]:
    """用既有 execute_candidate 重建合法对象；缓存坏标志/引用/签名均显式排除。"""
    skipped: Counter = Counter()
    out: List[K.CandidateStep] = []
    for cached_delta, cache_valid, cache_sig in cached:
        try:
            delta = dict_to_delta(cached_delta)
            # 空完整Δ可以是有效非gold对照；只有gold/prefix子集强制非空。
            problems = validate_delta(g_t, delta, max_actions, require_nonempty=False)
        except Exception:
            skipped["candidate_deserialize_failed"] += 1
            continue
        if problems:
            skipped["candidate_invalid_delta"] += 1
            for problem in problems:
                skipped["candidate_" + problem.split(":", 1)[0]] += 1
            continue
        cand = K.execute_candidate(g_t, delta)
        if not cache_valid:
            skipped["candidate_cache_invalid"] += 1
            continue
        if not cand.valid or cand.next_state is None:
            skipped["candidate_rebuild_invalid"] += 1
            continue
        sig = cand.next_state.signature()
        if sig != cache_sig:
            skipped["candidate_signature_mismatch"] += 1
            continue
        out.append(cand)
    return out, dict(skipped)


def prepare_training_sample(view: Dict[str, Any], labels: Dict[str, Any], sample: int,
                            seed: int = 0, max_actions: int = MAX_ACTIONS,
                            max_prefix_pairs: int = 32) -> PreparedSample:
    skipped: Counter = Counter()
    g_t = view["g_t"]
    gold = labels["gold_delta"]
    cur_keys = view["cur_keys"]
    gold_problems = validate_delta(g_t, gold, max_actions)
    empty = PreparedSample(sample, g_t, cur_keys, gold, [], [], {}, usable=False)
    if gold_problems:
        for problem in gold_problems:
            skipped["gold_" + problem.split(":", 1)[0]] += 1
        empty.skipped = dict(skipped)
        return empty
    if set(cur_keys) != set(g_t.atoms) or len(cur_keys) != len(g_t.atoms):
        empty.skipped = {"invalid_cur_keys": 1}
        return empty
    negatives, cskip = rebuild_cached_candidates(g_t, view["candidates"], max_actions)
    skipped.update(cskip)
    gold_key = K.canonical_delta_key(gold)
    full_negatives: List[K.CandidateStep] = []
    for cand in negatives:
        sig = cand.next_state.signature()
        if labels.get("gold_next_sig") is not None and sig == labels["gold_next_sig"]:
            skipped["full_gold_state_excluded"] += 1
            continue
        if K.canonical_delta_key(cand.delta) == gold_key:
            skipped["full_gold_delta_excluded"] += 1
            continue
        full_negatives.append(cand)
    if not full_negatives:
        skipped["full_no_negative"] += 1
    pairs, pskip = build_prefix_pairs(gold, full_negatives, view["chain_id"], view["step"],
                                      seed, max_prefix_pairs)
    skipped.update(pskip)
    if not pairs:
        skipped["prefix_no_pairs"] += 1
    skipped["unsupported_action"] += sum(v for k, v in skipped.items() if "unsupported" in k)
    return PreparedSample(sample, g_t, cur_keys, gold, full_negatives, pairs, dict(skipped), True)


def full_info_nce(scores: torch.Tensor) -> Dict[str, Any]:
    """scores[0]=gold，其余全是已排除 gold state/key 的有效候选。"""
    if scores.ndim != 1 or scores.numel() < 2:
        return {"loss": None, "used": False, "skipped": {"full_no_negative": 1}}
    loss = Fn.cross_entropy(scores.unsqueeze(0), scores.new_zeros((1,), dtype=torch.long))
    return {"loss": loss, "used": True, "skipped": {}}


def coverage_batch_loss(model: CoverageRanker, enc_out: Dict[str, Any],
                        samples: Sequence[PreparedSample], full_weight: float = 1.0,
                        prefix_weight: float = 1.0) -> Dict[str, Any]:
    """无 pair 返回 loss=None/used=0；绝不将零张量冒充一个有效训练样本。"""
    full_losses: List[torch.Tensor] = []
    prefix_losses: List[torch.Tensor] = []
    skipped: Counter = Counter()
    full_used = 0
    pos_gt_neg = 0
    per_sample: List[Dict[str, Any]] = []
    for rec in samples:
        skipped.update(rec.skipped)
        one = {"sample": rec.sample, "full_used": False, "prefix_pairs": 0,
               "pos_gt_neg": 0, "usable": rec.usable}
        if not rec.usable:
            skipped["unusable_sample"] += 1
            per_sample.append(one)
            continue
        base = {"sample": rec.sample, "g_t": rec.g_t, "cur_keys": rec.cur_keys}
        if rec.full_negatives:
            items = [dict(base, delta=rec.gold_delta, eos=True)]
            items += [dict(base, delta=c.delta, eos=True) for c in rec.full_negatives]
            scores = model.score_many(enc_out, items)
            fl = full_info_nce(scores)
            if fl["used"]:
                full_losses.append(fl["loss"])
                full_used += 1
                one["full_used"] = True
        if rec.prefix_pairs:
            items: List[Dict[str, Any]] = []
            for pair in rec.prefix_pairs:
                items.append(dict(base, delta=pair.positive, eos=False))
                items.append(dict(base, delta=pair.negative, eos=False))
            scores = model.score_many(enc_out, items).reshape(-1, 2)
            losses = Fn.softplus(scores[:, 1] - scores[:, 0])
            prefix_losses.append(losses)
            good = int((scores[:, 0] > scores[:, 1]).sum().item())
            pos_gt_neg += good
            one.update(prefix_pairs=len(rec.prefix_pairs), pos_gt_neg=good)
        per_sample.append(one)
    full_mean = torch.stack(full_losses).mean() if full_losses else None
    prefix_mean = torch.cat(prefix_losses).mean() if prefix_losses else None
    terms = []
    if full_mean is not None and full_weight:
        terms.append(float(full_weight) * full_mean)
    if prefix_mean is not None and prefix_weight:
        terms.append(float(prefix_weight) * prefix_mean)
    total = sum(terms) if terms else None
    n_prefix = sum(x["prefix_pairs"] for x in per_sample)
    if total is not None and (not torch.isfinite(total) or
                              (full_mean is not None and not torch.isfinite(full_mean)) or
                              (prefix_mean is not None and not torch.isfinite(prefix_mean))):
        raise ValueError("coverage loss 含 NaN/Inf")
    return {"loss": total, "full_loss": full_mean, "prefix_loss": prefix_mean,
            "full_used": full_used, "prefix_pairs": n_prefix,
            "pos_gt_neg": pos_gt_neg, "skipped": dict(skipped), "per_sample": per_sample}
