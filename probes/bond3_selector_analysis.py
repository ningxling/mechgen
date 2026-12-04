# -*- coding: utf-8 -*-
"""bond_changes=3：Ranker退化根因与固定K补源的配对验证。"""
from __future__ import annotations
import argparse, hashlib, json, pickle, sys, types
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from unittest.mock import patch
import torch
from mechgen.p2.schema import dict_to_delta, dict_to_graph
from mechgen.p3 import batching as B, candidate as K, propose as P
from mechgen.p3 import coverage_beam as CB
from mechgen.p3.encoder import Encoder
from mechgen.p3.ranker import Ranker
from mechgen.p3.precompute import read_cache
from probes.probe_p3_lite0_score_first import ROOT, _OriginalRankerScorer
from probes import lite0_stream_select as stream


def canon(d):
    return K.canonical_delta_key(d)


def smiles(g):
    # 仅用于比较Kekulé/表示层差异；pool去重与指标永远用Graph.signature
    return K._chem_identity(g)


def sigs(candidates):
    return [c.next_state.signature() for c in candidates]


def k_pool(k, baseline, legal_ranked, score_by_key, tail=False):
    if k >= 128:
        return baseline
    if k <= 0:
        return [x[2] for x in legal_ranked[:128]]
    chosen, seen = [], set()
    # head：前K个mean状态；tail：保留mean尾部的K个状态，仍给Ranker最多128-K个主位置
    source = baseline[-k:] if tail else baseline[:k]
    for cand in source:
        sig = cand.next_state.signature()
        if sig not in seen:
            seen.add(sig)
            chosen.append(cand)
    for cand in (x[2] for x in legal_ranked):
        sig = cand.next_state.signature()
        if sig in seen:
            continue
        seen.add(sig)
        chosen.append(cand)
        if len(chosen) >= 128:
            break
    # 保留CB原始Ranker顺序（包括同分决胜），不在子集里重新定义排序
    chosen_delta_keys = {c.delta_key for c in chosen}
    return [x[2] for x in legal_ranked if x[2].delta_key in chosen_delta_keys]


def evaluate(rec, context, ks):
    g_t = dict_to_graph(rec["g_t"])
    keys = rec["inputs"]["cores"][0]["keys"]
    sample = types.SimpleNamespace(inputs=rec["inputs"], kind=rec["kind"])
    b = B.collate([sample])
    enc, prop, scorer = context
    with torch.no_grad():
        eo = enc(b)
        po = prop(eo, b)
        edits = P._collect_edits(po, b, g_t, keys, 96)
        source = CB._new_cost()
        states, payloads = CB.coverage_beam(
            edits, g_t, keys, "cpu", 128, 8,
            prefix_mode="raw_mean", sample=0, stats=source)
        completed = CB._prepare_completed(states, payloads, edits, g_t, True, source)

    original_execute = K.execute_candidate
    cache = {}

    def execute(g, delta):
        if g is not g_t:
            raise AssertionError("合法化缓存串用了不同反应图")
        key = canon(delta)
        if key not in cache:
            cache[key] = original_execute(g, delta)
        return cache[key]

    # 直接复用已验证的原始末级，避免重写baseline或Lite-0。
    with patch.object(K, "execute_candidate", execute):
        baseline = CB._finalize_from_completed(
            completed, g_t, keys, 128, "raw_mean", False,
            None, None, 0, 4096, CB._new_cost())
        ranker = CB._finalize_from_completed(
            completed, g_t, keys, 128, "model", False,
            scorer, eo, 0, 4096, CB._new_cost())
    # CB score-first只为入选候选做合法化；全部诊断对象在下方再逐一复核。
    # CB 是score-first的精确基线；重复execute不可改变化学终态
    for entry in completed[:2]:
        a = cache[canon(entry.delta)]
        b2 = original_execute(g_t, entry.delta)
        assert a.valid == b2.valid
        if a.next_state is not None and b2.next_state is not None:
            assert a.next_state.signature() == b2.next_state.signature()

    # 全部合法Δ保留，构造同原Ranker.score第一关键字的顺序
    # 所有completed都沿用CB原打分接口与tie-break；过滤只发生在排序之后
    with torch.no_grad():
        items = CB._complete_items(completed, g_t, keys, 0)
        all_scores = CB._score_items(
            eo, items, scorer, 4096, CB._new_cost(), "complete")
    ordered_indices = CB._rank_by_score(completed, all_scores)
    legal = []
    for order_idx in ordered_indices:
        entry = completed[order_idx]
        cand = execute(g_t, entry.delta)
        if cand.valid and cand.next_state is not None:
            legal.append((order_idx, entry, cand))
    score_by_key = {canon(e.delta): float(all_scores[i]) for i, e in enumerate(completed)}
    ranked = legal
    mean_sorted = sorted(legal, key=lambda x: (-x[1].raw_mean, x[0]))
    # CB末级只返回至多max_pool个候选；应比对相同长度的前缀。
    if [x[2] for x in ranked[:len(ranker)]] != ranker:
        debug = {"raw_completed_count": len(completed),
                 "legal_count": len(legal), "cb_count": len(ranker),
                 "ranked_count": len(ranked),
                 "first_mismatches": []}
        for j, (cb_c, rb_tuple) in enumerate(zip(ranker, ranked)):
            rbc = rb_tuple[2]
            if cb_c.delta != rbc.delta or cb_c.next_state.signature() != rbc.next_state.signature():
                debug["first_mismatches"].append({
                    "position": j, "cb_delta": canon(cb_c.delta),
                    "rebuilt_delta": canon(rbc.delta),
                    "cb_valid": cb_c.valid, "rebuilt_valid": rbc.valid,
                    "cb_score": score_by_key.get(canon(cb_c.delta)),
                    "rebuilt_score": score_by_key.get(canon(rbc.delta)),
                    "rebuilt_raw_mean": rb_tuple[1].raw_mean,
                })
                if len(debug["first_mismatches"]) >= 3:
                    break
        print("RANKER_ENDPOINT_MISMATCH", json.dumps(debug, ensure_ascii=False), flush=True)
        raise AssertionError(debug)
    target = rec["gold_next_sig"]
    outputs = {}
    for k in ks:
        pool = k_pool(k, baseline, ranked, score_by_key)
        assert len(pool) <= 128 and len(set(sigs(pool))) == len(pool)
        if k >= 128:
            assert sigs(pool) == sigs(baseline)
        elif k <= 0:
            assert sigs(pool) == sigs(ranker)
        rank = next((i + 1 for i, c in enumerate(pool)
                     if c.next_state.signature() == target), None)
        outputs[str(k)] = {"hit": int(target in sigs(pool)),
                           "rank": rank, "pool_n": len(pool)}
    # 尾池保留只使用原mean候选，不引入任何gold依赖规则
    for k in ks:
        if not (0 < k < 128):
            continue
        pool = k_pool(k, baseline, ranked, score_by_key, tail=True)
        assert len(pool) <= 128 and len(set(sigs(pool))) == len(pool)
        rank = next((i + 1 for i, c in enumerate(pool)
                     if c.next_state.signature() == target), None)
        outputs[f"tail{k}"] = {"hit": int(target in sigs(pool)),
                               "rank": rank, "pool_n": len(pool)}

    # 只读诊断：状态匹配的候选及其在完整mean/Ranker排序中的位置
    mean_position = {canon(c.delta): j for j, (_, _, c) in enumerate(mean_sorted)}
    rank_position = {canon(c.delta): j for j, (_, _, c) in enumerate(ranked)}
    gd = dict_to_delta(rec["gold_delta"])
    gkey = canon(gd)
    target_matches = []
    for i, e, c in legal:
        k2 = canon(e.delta)
        if c.next_state.signature() != target:
            continue
        target_matches.append({
            "same_gold_delta": k2 == gkey,
            "delta_key": k2,
            "mean_legal_rank": mean_position[k2],
            "ranker_legal_rank": rank_position[k2],
            "raw_mean": float(e.raw_mean),
            "ranker_score": score_by_key[k2],
            "smiles": smiles(c.next_state),
        })
    # gold本体的合法化与表示，仅用于事后比较
    try:
        gold_result = execute(g_t, gd)
        gold_valid = bool(gold_result.valid and gold_result.next_state is not None)
        gold_graph = gold_result.next_state
        gold_sm = smiles(gold_graph)
        target_gold_sig = gold_graph.signature() if gold_graph is not None else None
    except Exception as exc:
        gold_valid = False
        gold_sm = None
        target_gold_sig = None
    for m in target_matches:
        m["same_canonical_smiles"] = (
            None if m["smiles"] is None or gold_sm is None else m["smiles"] == gold_sm)
    return {"target_apply_valid": gold_valid,
            "target_graph_signature_matches_gold": target_gold_sig == target,
            "direct_gold_delta_in_completed": any(canon(e.delta) == gkey for e in completed),
            "gold_delta": rec["gold_delta"],
            "matches": target_matches,
            "baseline": outputs["128"], "ranker": outputs["0"],
            "methods": outputs,
            "prefix_states": len(states),
            "raw_completed": source["raw_completed"],
            "completed_unique": len(completed),
            "valid_completed": len(legal),
            "actual_execute_calls_for_completed": len(cache)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "data/p3_full128_results/best_checkpoint.pt"))
    ap.add_argument("--cache", default=str(ROOT / "data/p3_cache_val_ep28_b128p128"))
    ap.add_argument("--vocab", default=str(ROOT / ".tmp/vocab_weights.pkl"))
    ap.add_argument("--history", default=str(ROOT / "data/p3_lite0_score_first_ep2_val41745_merged.jsonl"))
    ap.add_argument("--target-limit", type=int, default=0)
    ap.add_argument("--only-target-indices", default="", help="仅复查给定的退化cache_index，逗号分隔")
    ap.add_argument("--control-limit", type=int, default=64)
    ap.add_argument("--k-list", default="0,16,32,64,96,101,128")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if args.target_limit < 0 or args.control_limit < 0:
        raise ValueError("target/control limit必须非负")
    with open(args.vocab, "rb") as f:
        vocab = pickle.load(f)["vocab"]
    with open(args.history, encoding="utf-8") as f:
        prev = [json.loads(x) for x in f if x.strip()]
    hist_cfg = prev[0]["config"]
    assert hist_cfg["original_ranker_forward_direct"]
    assert hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest() == hist_cfg["ckpt_sha256"]
    assert vocab.content_hash() == hist_cfg["vocab_hash"]
    by_id = {x["cache_index"]: x for x in prev[1:]}
    # 退化身份仅从真实gold_delta的bond数定义；不手工挑选index
    target_ids, seen = set(), 0
    for i, rec in enumerate(read_cache(Path(args.cache))):
        seen += 1
        if len(rec["gold_delta"].get("bond") or []) == 3:
            old = by_id[i]
            if old["raw_hit"] == 1 and old["model_hit"] == 0:
                target_ids.add(i)
    assert seen == len(by_id)
    ordered_targets = sorted(target_ids)
    if args.only_target_indices:
        subset = {int(x) for x in args.only_target_indices.split(",")}
        if not subset <= target_ids:
            raise ValueError(f"指定索引不在退化集合中: {sorted(subset - target_ids)}")
        ordered_targets = sorted(subset)
    elif args.target_limit:
        ordered_targets = ordered_targets[:args.target_limit]
    assert ordered_targets, "没有匹配到三键退化样本"
    if len(ordered_targets) != 118 and not (args.target_limit or args.only_target_indices):
        raise AssertionError(f"退化样本不是预期的118而是{len(ordered_targets)}")

    grid = [round(i * (len(by_id) - 1) / max(args.control_limit - 1, 1))
            for i in range(args.control_limit)]
    control_ids = set(grid) - target_ids
    all_need = target_ids.union(control_ids)
    wanted_records = {}
    for i, rec in enumerate(read_cache(Path(args.cache))):
        if i in all_need:
            wanted_records[i] = rec
    assert set(wanted_records) == all_need
    selected_ids = ordered_targets + sorted(control_ids)
    chosen = [wanted_records[i] for i in selected_ids]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    enc = Encoder(vocab, d_model=128, n_layers=4)
    prop = P.Proposer(128)
    ranker = Ranker(128)
    enc.load_state_dict(ck["enc"])
    prop.load_state_dict(ck["prop"])
    ranker.load_state_dict(ck["rank"])
    enc.eval(); prop.eval(); ranker.eval()
    ks = [int(x) for x in args.k_list.split(",")]
    assert ks[0] == 0 and ks[-1] == 128
    context = (enc, prop, _OriginalRankerScorer(ranker))
    progress = Path(args.out).with_suffix(".jsonl")
    variant_names = [str(k) for k in ks] + [f"tail{k}" for k in ks if 0 < k < 128]
    header = {"type": "config", "ckpt": args.ckpt,
              "ckpt_sha256": hist_cfg["ckpt_sha256"], "selected_ids": selected_ids,
              "ks": variant_names, "pool": 128, "tail_policy": "mean尾部K + Ranker余下位置"}
    previous = {}
    if args.resume:
        old_lines = progress.read_text(encoding="utf-8").splitlines()
        if not old_lines or json.loads(old_lines[0]) != header:
            raise ValueError("resume配置与已有进度不一致")
        for line in old_lines[1:]:
            assert line.strip(), "resume有空记录"
            row = json.loads(line)
            assert "error" not in row, f"resume包含错误记录: {row}"
            assert set(row["methods"]) == {str(k) for k in ks}
            assert row["cache_index"] in selected_ids and row["cache_index"] not in previous
            previous[row["cache_index"]] = row
        assert list(previous) == selected_ids[:len(previous)], "resume前段不连续，拒绝拼接"
    elif (Path(args.out).exists() or progress.exists()) and not args.overwrite:
        raise FileExistsError("结果已存在，请提供新路径、--overwrite或正确的--resume")
    if not args.resume:
        progress.write_text(json.dumps(header, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {k: {"targets_n": 0, "targets_hit": 0, "controls_n": 0,
                   "controls_hit": 0, "top1": 0, "top5": 0,
                   "new_vs_raw": 0, "lost_vs_raw": 0} for k in variant_names}

    def accumulate(d):
        assert set(d["methods"]) == set(variant_names)
        for k, o in d["methods"].items():
            g = summary[k]
            is_target = d["is_degenerate"]
            assert is_target == (d["cache_index"] in target_ids)
            g["targets_n" if is_target else "controls_n"] += 1
            g["targets_hit" if is_target else "controls_hit"] += o["hit"]
            g["top1"] += int(o["rank"] == 1)
            g["top5"] += int(o["rank"] is not None and o["rank"] <= 5)
            if is_target:
                g["new_vs_raw"] += int(o["hit"] and not d["baseline"]["hit"])
                g["lost_vs_raw"] += int(d["baseline"]["hit"] and not o["hit"])
            else:
                g.setdefault("controls_new_vs_raw", 0)
                g["controls_new_vs_raw"] += int(o["hit"] and not d["baseline"]["hit"])
                g.setdefault("controls_lost_vs_raw", 0)
                g["controls_lost_vs_raw"] += int(d["baseline"]["hit"] and not o["hit"])

    for i in selected_ids:
        if i in previous:
            accumulate(previous[i])
    done = len(previous)
    peak = stream.process_memory(8.0)
    results = []
    with progress.open("a", encoding="utf-8") as f, patch.object(
            K, "inject_gold_oracle", side_effect=AssertionError("禁止gold注入")):
        for rec in chosen:
            if done >= len(selected_ids):
                break
            cache_index = selected_ids[done]
            if cache_index in previous:
                continue
            try:
                d = evaluate(rec, context, ks)
                d["cache_index"] = cache_index
                d["is_degenerate"] = cache_index in target_ids
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                results.append(d)
                accumulate(d)
                done += 1
                if done % 8 == 0:
                    m = stream.process_memory(8.0)
                    peak["working_set_mb"] = max(peak["working_set_mb"], m["working_set_mb"])
                    peak["peak_working_set_mb"] = max(peak["peak_working_set_mb"], m["peak_working_set_mb"])
                    print(json.dumps({"done": done, "total": len(chosen),
                                      "target_done": sum(x["is_degenerate"] for x in results),
                                      "memory": m}, ensure_ascii=False), flush=True)
            except Exception as e:
                f.write(json.dumps({"cache_index": cache_index,
                                    "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n")
                raise
    final = {"config": {"checkpoint": args.ckpt, "pool": 128,
                        "ks": ks, "target_ids": ordered_targets,
                        "control_ids": sorted(control_ids),
                        "group_rule": "raw命中且原Ranker丢失",
                        "target_count": len(ordered_targets),
                        "control_count": len(control_ids)},
             "summary": summary,
             "memory_profile": peak,
             "tail_definition": "tailK=原mean池最后K个不同state，另外按原Ranker分数顺序补空位至128",
             "diagnostic_source": str(progress),
             "scope": "只对已完成同源候选重新分配state配额；不改变prefix、化学规则或gold注入"}
    Path(args.out).write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
