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
    print(f"{sum(checks)} 通过 / {len(checks)-sum(checks)} 失败")
    return 0 if all(checks) else 1

if __name__ == "__main__":
    raise SystemExit(main())
