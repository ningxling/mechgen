# -*- coding: utf-8 -*-
"""预计算输入契约审计：val/test 也必须复用 train vocab，禁止 split 特征索引漂移。"""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mechgen.p3.precompute as PC


def main():
    checks = []
    def check(name, fn):
        try:
            fn(); checks.append(True); print(f"  [OK] {name}")
        except Exception as e:
            checks.append(False); print(f"  [FAIL] {name}: {e}")
            import traceback; traceback.print_exc()

    def t_split_uses_train_vocab():
        calls = []
        class DummyVocab:
            def content_hash(self): return "dummy"
        old_fit, old_iter, old_init = PC.fit_vocab, PC.iter_samples, PC._init_worker
        try:
            PC.fit_vocab = lambda data, split: calls.append(split) or DummyVocab()
            PC.iter_samples = lambda *args, **kw: iter([])
            PC._init_worker = lambda *args, **kw: None
            with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
                man = PC.precompute("dummy", d, "dummy.pt", split="val", workers=1)
            assert calls == ["train"], f"val 预计算却拟合 {calls}"
            assert man["split"] == "val" and man["steps"] == 0
        finally:
            PC.fit_vocab, PC.iter_samples, PC._init_worker = old_fit, old_iter, old_init
    check("val/test 预计算固定使用 train vocab", t_split_uses_train_vocab)

    def t_generator_config_propagates():
        import types
        import mechgen.p3.evaluate as EV
        prop = types.SimpleNamespace(n_center=16, top_pairs=120)
        old_load, old_g = EV.load_model, dict(PC._G)
        try:
            EV.load_model = lambda *args: (object(), prop, object(), object())
            PC._init_worker("x", "y", "gpu", "cpu", 64, 256, 48, 32, 99)
            assert prop.n_center == 32 and prop.top_pairs == 99
            assert PC._G["beam_width"] == 64 and PC._G["max_pool"] == 256 and PC._G["top_edits"] == 48
        finally:
            EV.load_model = old_load; PC._G.clear(); PC._G.update(old_g)
    check("worker 生成参数及 pair 中心配置透传", t_generator_config_propagates)

    def t_resume_cache_and_atomic_shards():
        import types
        class DummyVocab:
            def content_hash(self): return "dummy"
        samples = [types.SimpleNamespace(chain_id=f"c{i}", step=i, kind="original") for i in range(3)]
        def rec(s): return {"chain_id": s.chain_id, "step": s.step, "kind": s.kind}
        old_fit, old_iter, old_init, old_worker = PC.fit_vocab, PC.iter_samples, PC._init_worker, PC._worker_fn
        try:
            PC.fit_vocab = lambda *args: DummyVocab()
            PC.iter_samples = lambda *args, **kw: iter((s, None) for s in samples)
            PC._init_worker = lambda *args, **kw: None
            PC._worker_fn = lambda item: rec(item[0])
            with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
                out = Path(d)
                PC.write_records(out, [rec(s) for s in samples[:2]], 0)
                assert not (out / ".cache-00000.pkl.zst.tmp").exists(), "原子写残留临时分片"
                man = PC.precompute("dummy", d, "x.pt", split="train", workers=1, resume_cache=True)
                assert (man["steps"], man["run_steps"], man["resumed_records"], man["shards"]) == (3, 1, 2, 2), man
                got = [PC._cache_identity(r) for r in PC.read_cache(out)]
                assert got == [("c0", 0, "original"), ("c1", 1, "original"), ("c2", 2, "original")], got
            with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
                out = Path(d)
                PC.write_records(out, [rec(samples[0])], 0); PC.write_records(out, [rec(samples[0])], 1)
                try:
                    PC._resume_cache_state(out)
                    raise AssertionError("重复缓存未被拒绝")
                except ValueError as e:
                    assert "重复" in str(e)
        finally:
            PC.fit_vocab, PC.iter_samples, PC._init_worker, PC._worker_fn = old_fit, old_iter, old_init, old_worker
    check("断点续算身份去重+原子分片+累计manifest", t_resume_cache_and_atomic_shards)
    print(f"{sum(checks)} 通过 / {len(checks)-sum(checks)} 失败")
    return 0 if all(checks) else 1

if __name__ == "__main__":
    raise SystemExit(main())
