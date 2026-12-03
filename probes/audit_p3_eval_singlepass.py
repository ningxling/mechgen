# -*- coding: utf-8 -*-
"""单遍评估与旧 val_metric + 全字段逐项一致性审计。"""
from __future__ import annotations
import argparse, itertools, json, tempfile
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p3.precompute import read_cache, write_records
import tools.eval_p3_cached as EC
from mechgen.p3.train_batched import val_metric as reference_metric


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "p3_cache_gz_t2"))
    args = ap.parse_args(argv)
    cache = Path(args.cache)
    if not cache.is_dir():
        raise FileNotFoundError(f"审计缓存目录不存在: {cache}")
    ckpt = ROOT / "data" / "p3_trial128_best" / "ckpt_ep28.pt"
    vw = ROOT / ".tmp" / "vocab_weights.pkl"
    recs = list(itertools.islice(read_cache(cache), 16))
    outputs = {}
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
        write_records(Path(d), recs, 0)
        for cross in (False, True):
            out = ROOT / ".tmp" / ("eval_fast.json" if not cross else "eval_crosscheck.json")
            argv = ["--cache", d, "--ckpt", str(ckpt), "--vocab-weights", str(vw),
                    "--device", "cpu", "--limit", "16", "--out", str(out)]
            if cross:
                argv.append("--crosscheck")
            if cross:
                EC.main(argv)
            else:
                original = EC.val_metric
                EC.val_metric = lambda *args, **kw: (_ for _ in ()).throw(
                    AssertionError("单遍模式错误地重复调用了 val_metric"))
                try:
                    EC.main(argv)
                finally:
                    EC.val_metric = original
            outputs[cross] = json.loads(out.read_text(encoding="utf-8"))
    a, b = outputs[False], outputs[True]
    assert a["overall"] == b["overall"], (a["overall"], b["overall"])
    assert a["stratified"] == b["stratified"], "分层字段与旧对照不一致"
    assert a["single_pass_metrics"] and not b["single_pass_metrics"]
    assert a["overall"]["val_samples"] == 16
    # 旧 val_metric 独立复核总体指标
    from mechgen.p3.encoder import Encoder
    from mechgen.p3 import propose as P, ranker as R
    import pickle, torch
    with open(vw, "rb") as f:
        vocab = pickle.load(f)["vocab"]
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
        write_records(Path(d), recs, 0)
        enc = Encoder(vocab, d_model=128, n_layers=4)
        prop = P.Proposer(128); rank = R.Ranker(128)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        enc.load_state_dict(ck["enc"]); prop.load_state_dict(ck["prop"]); rank.load_state_dict(ck["rank"])
        manual = reference_metric(enc, prop, rank, d, torch.device("cpu"), limit=0)
        assert manual == a["overall"], (manual, a["overall"])
    print("  [OK] 单遍overall==crosscheck==val_metric，所有分层字段一致，limit=16边界正确")
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as d:
        cache_dir = Path(d) / "cache"; cache_dir.mkdir()
        write_records(cache_dir, recs, 0)
        model_dir = Path(d) / "model"; model_dir.mkdir()
        bare_ckpt = model_dir / "ckpt.pt"
        torch.save(torch.load(ckpt, map_location="cpu", weights_only=False), bare_ckpt)
        out = Path(d) / "fallback.json"
        EC.main(["--cache", str(cache_dir), "--ckpt", str(bare_ckpt),
                 "--vocab-weights", str(vw), "--device", "cpu", "--limit", "16", "--out", str(out)])
        fb = json.loads(out.read_text(encoding="utf-8"))
        assert fb["model_metadata"] == {"d_model": 128, "n_layers": 4,
                                         "source": "checkpoint_encoder_shapes"}, fb["model_metadata"]
        assert fb["overall"] == a["overall"]
    print("  [OK] 无manifest时仅从Encoder结构恢复d_model/n_layers")
    with tempfile.TemporaryDirectory(dir=str(ROOT / ".tmp")) as empty:
        try:
            out_path = str(Path(empty) / "empty.json")
            EC.main(["--cache", empty, "--ckpt", str(ckpt), "--vocab-weights", str(vw),
                     "--device", "cpu", "--out", out_path])
            raise AssertionError("空缓存未被拒绝")
        except ValueError as e:
            assert "为空" in str(e), str(e)
    print("  [OK] 单遍路径没有重复调用旧val_metric")
    print("  [OK] 空缓存显式拒绝，不产出伪零样本指标")
    print("4 通过 / 0 失败")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
