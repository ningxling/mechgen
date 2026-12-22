"""F0_v2 calibrated no-undo elementary-step sampler and node proposal stream.

Preserves exact numerical parity with MechGen G2.6 (eval_final_v3.py / f0v2.py):
  - BATCH = 16, MODES = {"base": 1.0, "warm": 1.35, "explore": 1.0}
  - exact_inverse = False
  - model_lp computed strictly under the ORIGINAL unmasked legality mask
  - draw_lp reflects temperature + no_undo + explore proposal masks
  - Zero dependency on training caches or ep4_stop_best.pt
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np

from . import core as C
from . import guard
from .localize import check_source
from .op_decomposer import Op, apply_ops
from .state_comparator import malformed_problems, resonance_invariant_key, state_key

BATCH = 16
MODES = {"base": 1.0, "warm": 1.35, "explore": 1.0}
KIND_NAMES = ("FORM", "CLEAVE")


def digest_key(k) -> str:
    return hashlib.sha256(repr(k).encode()).hexdigest()


def identify(g) -> tuple[str, str]:
    return digest_key(resonance_invariant_key(g)), digest_key(state_key(g))


def describe(source, graph) -> dict:
    bonds = sorted(
        (a, b, graph.bonds.get((a, b), 0) - source.bonds.get((a, b), 0))
        for a, b in source.bonds.keys() | graph.bonds.keys()
        if source.bonds.get((a, b)) != graph.bonds.get((a, b))
    )
    charges = sorted(
        (k, a.charge - source.atoms[k].charge)
        for k, a in graph.atoms.items()
        if a.charge != source.atoms[k].charge
    )
    center = sorted({k for a, b, _ in bonds for k in (a, b)} | {k for k, _ in charges})
    return dict(center=center, bonds=bonds, charges=charges)


def to_ops(keys, path):
    ops = []
    for i, j, k, w in path:
        pair = tuple(sorted((keys[i], keys[j])))
        ops.append(Op(pair, KIND_NAMES[k], pair[w]))
    return ops


def _state_matches_replay(got, keys, final_order, final_charge) -> bool:
    n = len(keys)
    if final_order.shape != (n, n) or final_charge.shape != (n,):
        return False
    if set(got.atoms) != set(keys):
        return False
    charge = np.asarray([got.atoms[k].charge for k in keys], dtype=final_charge.dtype)
    if not np.array_equal(final_charge, charge):
        return False
    order = np.zeros((n, n), dtype=final_order.dtype)
    idx = {k: i for i, k in enumerate(keys)}
    for (a, b), o in got.bonds.items():
        i, j = idx[a], idx[b]
        order[i, j] = o
        order[j, i] = o
    return bool(np.array_equal(final_order, order))


def _sample_index(torch, name, probs, sample_rows, gen, op_step):
    rows = sample_rows
    bad_prob = rows & (
        ~torch.isfinite(probs).all(dim=-1)
        | (probs < 0).any(dim=-1)
        | (probs.sum(dim=-1) <= 0)
    )
    if bool(bad_prob.any()):
        ids = bad_prob.nonzero().flatten()[:8].detach().cpu().tolist()
        detail = [
            {"row": int(r), "probs": probs[r].detach().float().cpu().tolist(), "sum": float(probs[r].sum().detach().cpu())}
            for r in ids
        ]
        raise RuntimeError(f"Illegal sampling probability: head={name} op_step={op_step} rows={json.dumps(detail)}")
    try:
        idx = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
    except Exception as exc:
        ids = rows.nonzero().flatten()[:8].detach().cpu().tolist()
        detail = [{"row": int(r), "probs": probs[r].detach().float().cpu().tolist()} for r in ids]
        raise RuntimeError(f"multinomial failed: head={name} op_step={op_step} rows={json.dumps(detail)}") from exc
    bad_idx = rows & ((idx < 0) | (idx >= probs.shape[-1]))
    if bool(bad_idx.any()):
        ids = bad_idx.nonzero().flatten()[:8].detach().cpu().tolist()
        detail = [
            {"row": int(r), "sampled_index": int(idx[r].detach().cpu()), "probs": probs[r].detach().float().cpu().tolist()}
            for r in ids
        ]
        raise RuntimeError(f"Sampled index out of range: head={name} op_step={op_step} rows={json.dumps(detail)}")
    return idx


def _draw(torch, head, logs, active, gen, t):
    probs = torch.nan_to_num(torch.softmax(logs, dim=-1), nan=0.0)
    probs[~active] = 0.0
    probs[~active, 0] = 1.0
    return _sample_index(torch, head, probs, active, gen, t)


def _encode(torch, model, st, live, paths, cache, first):
    inputs = (st.elem, st.num_feat(), st.order, st.stereo, st.valid)
    if first:
        h = model.encode(*inputs)
        for i in live:
            cache[tuple(paths[i])] = h[i].clone()
        return h, BATCH
    names = {i: tuple(paths[i]) for i in live}
    missing = {name: i for i, name in names.items() if name not in cache}
    extra = {}
    if missing:
        rows = list(missing.values())
        hs = model.encode(*(a[rows] for a in inputs))
        for j, k in enumerate(missing):
            extra[k] = hs[j]
            if len(cache) < 192:
                cache[k] = hs[j].clone()
    sample_key = next(iter(names.values()))

    def find(k):
        return cache[k] if k in cache else extra[k]

    return torch.stack([find(names.get(i, sample_key)) for i in range(BATCH)]), len(missing)


def sample_no_undo(
    model, st, keys, seed: int, mode: str, previous, cache: dict,
    first: bool = False, max_ops: int | None = None, exact_inverse: bool = False,
):
    import torch
    from . import model_ops as mo
    from .model_graph_tensor import legality_mask_from_state
    from .model_net import MAX_OPS, masked_log_softmax

    if max_ops is None:
        max_ops = MAX_OPS
    guard.safe()
    with torch.inference_mode():
        gen = torch.Generator().manual_seed(seed)
        T = MODES[mode]
        active = torch.ones(BATCH, dtype=torch.bool)
        rows = torch.arange(BATCH)
        paths = [[] for _ in rows]
        parts = [[] for _ in rows]
        reasons = [mo.CAP] * BATCH
        forced = [False] * BATCH
        n = len(keys)
        if exact_inverse:
            forbid = torch.zeros((BATCH, n, n, 2, 2), dtype=torch.bool)
        else:
            forbid = torch.zeros((BATCH, n, n, 2), dtype=torch.bool)
        calls = encoded = decisions = 0
        for t in range(max_ops):
            live = active.nonzero().flatten().tolist()
            if not live:
                break
            h, count = _encode(torch, model, st, live, paths, cache, first)
            calls += int(count > 0)
            encoded += count
            decisions += len(live)
            cl = model.continue_logits(h, st.valid, torch.full((BATCH,), float(t))).float()
            cont = _draw(torch, "continue", cl, active, gen, t)
            lcont = cl.log_softmax(-1)[rows, cont].tolist()
            for i in live:
                parts[i].append([lcont[i]])
                if cont[i] == 0:
                    reasons[i] = mo.STOP
            active &= cont.bool()
            if not active.any():
                break

            mask = legality_mask_from_state(st.elem, st.E, st.Bsum, st.order, st.valid)
            ok_raw = mask.any(dim=(-1, -2))
            dead_raw = ~ok_raw.any(dim=(-1, -2))
            for i in (active & dead_raw).nonzero().flatten().tolist():
                reasons[i] = mo.NO_LEGAL_OP
            active &= ~dead_raw
            if not active.any():
                break

            forbid_5d = forbid if exact_inverse else forbid.unsqueeze(-1)
            clean_mask = mask & (~forbid_5d)
            has_clean = clean_mask.any(dim=(-1, -2, -3, -4))
            use_mask = torch.where(has_clean.view(-1, 1, 1, 1, 1), clean_mask, mask)
            ok_use = use_mask.any(dim=(-1, -2))

            lp_raw = masked_log_softmax(model.bond_logits(h).flatten(1), ok_raw.flatten(1))
            q = lp_raw / T
            q = q.masked_fill(~ok_use.flatten(1), -torch.inf)
            if t == 0 and mode == "explore" and previous:
                q = q.clone()
                for a, b in previous:
                    q[:8, a * n + b] = q[:8, b * n + a] = -torch.inf
                empty = ~torch.isfinite(q).any(-1)
                q[empty] = lp_raw[empty]
                forced = ((rows < 8) & ~empty & active).tolist()
            else:
                empty = ~torch.isfinite(q).any(-1)
                if empty.any():
                    q = q.clone()
                    q[empty] = lp_raw[empty]

            bond = _draw(torch, "bond", q, active, gen, t)
            i, j = bond // n, bond % n
            o = st.order[rows, i, j]

            k_logits = model.kind_logits(h, i, j, o)
            kl_raw = masked_log_softmax(k_logits, mask[rows, i, j].any(-1))
            kl_use = masked_log_softmax(k_logits, use_mask[rows, i, j].any(-1))
            k = _draw(torch, "kind", kl_use, active, gen, t)

            w_logits = model.which_logits(h, i, j, o, k)
            wl_raw = masked_log_softmax(w_logits, mask[rows, i, j, k])
            wl_use = masked_log_softmax(w_logits, use_mask[rows, i, j, k])
            w = _draw(torch, "which", wl_use, active, gen, t)

            actions = torch.stack((i, j, k, w), -1).tolist()
            scores = torch.stack((
                lp_raw[rows, bond],
                kl_raw[rows, k],
                wl_raw[rows, w],
                q.log_softmax(-1)[rows, bond],
                kl_use[rows, k],
                wl_use[rows, w],
            ), -1).tolist()
            for r in active.nonzero().flatten().tolist():
                paths[r].append(tuple(actions[r]))
                parts[r][-1].extend(scores[r])
                ai, aj, ak, aw = actions[r]
                if exact_inverse:
                    forbid[r, ai, aj, 1 - ak, aw] = True
                    forbid[r, aj, ai, 1 - ak, aw] = True
                else:
                    forbid[r, ai, aj, 1 - ak] = True
                    forbid[r, aj, ai, 1 - ak] = True
            st.apply(i[active], j[active], k[active], w[active], bidx=rows[active])

        result = []
        for r, path in enumerate(paths):
            trace = parts[r]
            model_lp = sum(sv[0] + (sum(sv[1:4]) if len(sv) > 1 else 0.0) for sv in trace)
            sampling_lp = sum(sv[0] + (sum(sv[4:7]) if len(sv) > 1 else 0.0) for sv in trace)
            assert math.isfinite(model_lp) and math.isfinite(sampling_lp)
            assert len(trace) == len(path) + int(reasons[r] != mo.CAP)
            ops = to_ops(keys, path)
            result.append(dict(
                raw=path,
                parts=trace,
                end=reasons[r],
                forced=forced[r],
                model_lp=model_lp,
                draw_lp=sampling_lp,
                mean_lp=model_lp / max(1, len(trace)),
                ops=[op.key() for op in ops],
            ))
        return result, dict(encoded=encoded, calls=calls, decisions=decisions)


def annotate(g, keys, rows, st) -> None:
    from . import model_ops as mo

    order, charge = st.order.numpy(), st.charge.numpy()
    visited = {}
    start = identify(g)[1]
    for r, row in enumerate(rows):
        ops = to_ops(keys, row["raw"])
        got = apply_ops(g, ops)
        if not _state_matches_replay(got, keys, order[r], charge[r]):
            raise AssertionError(("replay mismatch", row["raw"]))
        chain = []
        for t in range(1, len(ops) + 1):
            token = tuple(row["raw"][:t])
            if token not in visited:
                step = got if t == len(ops) else apply_ops(g, ops[:t])
                visited[token] = identify(step)
            chain.append(visited[token][0])
        row["prefix"] = chain[:-1]
        if not ops:
            row["reject"] = "empty"
            continue
        row["state"], row["exact"] = visited[tuple(row["raw"])]
        if malformed_problems(got):
            row["reject"] = "UNCOMPARABLE"
        elif C.check_atom_fields(got) or C.total_charge(g) != C.total_charge(got):
            row["reject"] = "invalid"
        elif row["end"] != mo.STOP:
            row["reject"] = row["end"]
        elif row["exact"] == start:
            row["reject"] = "self"
        else:
            row["reject"] = None
            row.update(describe(g, got))


class Stream:
    def __init__(self, model, g, seed: int):
        from . import model_ops as mo

        check_source(g)
        self.model, self.g, self.seed = model, g, seed
        self.cache = {}
        self.previous = set()
        self.round = 0
        self.base, names = mo.state_from_graphs([g], "cpu")
        self.keys = names[0]
        assert self.keys == sorted(g.atoms)

    def next(self, mode: str) -> dict:
        from .model_ops import BatchState

        guard.safe()
        start = time.monotonic()
        st = BatchState(*(
            v.repeat(BATCH, *([1] * (v.dim() - 1)))
            for v in (
                self.base.elem, self.base.charge, self.base.radicals, self.base.n_h,
                self.base.isotope, self.base.chiral, self.base.order, self.base.stereo,
                self.base.valid, self.base.V,
            )
        ))
        seed = self.seed + self.round * 1000003
        rows, stats = sample_no_undo(
            self.model, st, self.keys, seed, mode, self.previous, self.cache,
            first=(self.round == 0), exact_inverse=False,
        )
        annotate(self.g, self.keys, rows, st)
        self.previous.update(tuple(sorted(r["raw"][0][:2])) for r in rows if r["raw"])
        batch = dict(
            round=self.round, seed=seed, mode=mode, temperature=MODES[mode],
            rows=rows, ms=(time.monotonic() - start) * 1000, **stats,
        )
        self.round += 1
        return batch


class ColdStream(Stream):
    """Deterministic per-call seed derivation matching eval_final_v3.py."""

    def __init__(self, model, g, base_seed: int, calls_log: list):
        super().__init__(model, g, base_seed)
        self._base_seed = base_seed
        self._calls_log = calls_log

    def next(self, draw_mode: str) -> dict:
        from .localize import batch_seed
        from .chem import key as gkey

        meta = [gkey(self.g), self.round, draw_mode, [list(p) for p in sorted(self.previous)]]
        sd = batch_seed(self._base_seed, meta)
        meta.append(sd)
        self.seed = sd - self.round * 1000003
        b = super().next(draw_mode)
        assert (b["seed"], b["round"], b["mode"], len(b["rows"])) == (sd, self.round - 1, draw_mode, BATCH)
        self._calls_log.append([meta, b])
        return b
