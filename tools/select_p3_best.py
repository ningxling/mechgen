# -*- coding: utf-8 -*-
"""按 clean e2e hit@5 选 P3 best checkpoint；没有 val 监控时拒绝默认 last。"""
import argparse, hashlib, json, os, shutil
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
hist = json.loads((out / "train_history.json").read_text(encoding="utf-8"))
vals = [h for h in hist if h.get("val_samples") and h.get("val_e2e_hit", {}).get("5") is not None]
if not vals:
    raise SystemExit("历史没有任何 val_e2e_hit@5，拒绝默认选择最后 epoch")
def key(h):
    e = h["val_e2e_hit"]
    return (e["5"], e["10"], e["1"], h.get("val_proposal_recall", 0), -h["loss"])
best = max(vals, key=key)
src = out / f"ckpt_ep{best['epoch']}.pt"
if not src.exists():
    raise SystemExit(f"最佳 epoch 的 checkpoint 不存在: {src}")
tmp = out / ".best_checkpoint.pt.tmp"
shutil.copyfile(src, tmp)
dst = out / "best_checkpoint.pt"
os.replace(tmp, dst)
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
record = {"selected_by": "clean val e2e_hit@5 (tie: hit@10,hit@1,proposal,-loss)",
          "source": src.name, "sha256": sha, "metrics": best}
(out / "best_checkpoint.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False))
