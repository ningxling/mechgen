# -*- coding: utf-8 -*-
"""合并分段 GPU trial 日志为完整 history（按 epoch 后日志覆盖先日志）。"""
import json, re, sys
from pathlib import Path
pat = re.compile(r"ep(\d+) loss([0-9.]+) gold命中(\d+)/(\d+) rank启用(\d+) lr([0-9.eE+-]+) 用时([0-9.]+)s")
hist = {}
for arg in sys.argv[1:-1]:
    for line in Path(arg).read_text(encoding="utf-8").splitlines():
        m = pat.search(line)
        if m:
            ep, loss, gh, steps, used, lr, secs = m.groups()
            hist[int(ep)] = {"epoch": int(ep), "loss": float(loss), "gold_hit": int(gh),
                             "steps": int(steps), "rank_used": int(used), "lr": float(lr),
                             "seconds": float(secs)}
out = [hist[e] for e in sorted(hist)]
Path(sys.argv[-1]).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
assert [r["epoch"] for r in out] == list(range(30)), f"history epoch 不完整: {[r['epoch'] for r in out]}"
print(f"saved {len(out)} epochs ep0-29 -> {sys.argv[-1]}")
print("loss first/last", out[0]["loss"], out[-1]["loss"])
