# -*- coding: utf-8 -*-
"""合法 completed 候选的有界尾池保护。

这不是新renderer：只合并已合法化的 full-Delta CandidateStep。
注意：在合并后再按原Ranker排序时仍可能把尾部状态放在hit@k之外；
pool覆盖与hit@k会分别报告，不能混为一谈。
"""
from __future__ import annotations
from typing import Sequence
from mechgen.p3.candidate import CandidateStep


def merge_tail_pool(baseline: Sequence[CandidateStep], legal_ranked: Sequence[CandidateStep],
                    tail_quota: int, max_pool: int = 128) -> list[CandidateStep]:
    """保留baseline最末tail_quota个不同终态，以legal_ranked顺序补足至max_pool。

    baseline与legal_ranked必须来自同一次生成、同一g_t、同一completed源。
    baseline通常为原raw mean池；legal_ranked只有合法态，且已经按原始
    CB._rank_by_score排序。不允许gold参数、canonical SMILES去重或增加池大小。
    """
    if not 0 <= tail_quota <= max_pool:
        raise ValueError("tail_quota必须在[0, max_pool]内")
    if len(baseline) > max_pool:
        raise ValueError("baseline已经超过池预算")
    for c in list(baseline) + list(legal_ranked):
        if not c.valid or c.next_state is None:
            raise ValueError("传入候选项含非法或无终态对象")
    if len({c.delta_key for c in baseline}) != len(baseline):
        raise ValueError("baseline出现重复delta-key")
    if len({c.delta_key for c in legal_ranked}) != len(legal_ranked):
        raise ValueError("legal_ranked出现重复delta-key")
    # 生产端允许只提供够补齐池子的Ranker前缀，但不能漏掉实际保留的尾部Δ。
    protected = {c.delta_key for c in baseline[max(0, len(baseline)-tail_quota):]}
    if not protected <= {c.delta_key for c in legal_ranked}:
        raise ValueError("legal_ranked缺少被保护的mean尾部Δ，拒绝静默混池")

    if tail_quota == max_pool:
        # 保留现有mean端点，不额外改变其去重行为
        return list(baseline)
    chosen, seen = [], set()
    for c in baseline[max(0, len(baseline) - tail_quota):]:
        sig = c.next_state.signature()
        # 这是必需的状态去重；不使用canonical-SMILES身份
        if sig not in seen:
            seen.add(sig)
            chosen.append(c)
    for c in legal_ranked:
        sig = c.next_state.signature()
        if sig in seen:
            continue
        seen.add(sig)
        chosen.append(c)
        if len(chosen) >= max_pool:
            break
    chosen_keys = {c.delta_key for c in chosen}
    # 终局顺序沿用原始CB排序与raw_mean tie-break，不改化学或采样条件
    out = [c for c in legal_ranked if c.delta_key in chosen_keys]
    if len(out) > max_pool or len({c.next_state.signature() for c in out}) != len(out):
        raise AssertionError("尾池合并违反大小或signature去重约束")
    return out
