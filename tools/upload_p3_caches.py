# -*- coding: utf-8 -*-
"""仅上传已通过审计的 P3 缓存；CMW_KEY 仅从环境读取且不回显。"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--remote-root", default="proj/data")
    ap.add_argument("--audit-root", default=str(ROOT / ".tmp"))
    ap.add_argument("--out", default=str(ROOT / ".tmp" / "p3_upload_report.json"))
    a = ap.parse_args(argv)
    if not os.environ.get("CMW_KEY"):
        raise SystemExit("请先设置 CMW_KEY（不会回显或写入报告）")
    key = os.environ["CMW_KEY"]
    session = requests.Session(); session.headers["Authorization"] = "Bearer " + key
    base = "https://finlab.pku.edu.cn/computemart/api/compute/v1/workspace/files/upload"
    report = {"uploads": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for split in ("train", "val", "test"):
        name = f"p3_cache_{split}_ep28_b128p128"
        local = Path(a.cache_root) / name
        audit = json.loads((Path(a.audit_root) / f"p3_cache_{split}_audit.json").read_text(encoding="utf-8"))
        man = json.loads((local / "precompute_manifest.json").read_text(encoding="utf-8"))
        assert audit.get("passed") and audit["records"] == man["steps"] >= 1, f"{split} 未通过缓存验收"
        files = sorted(local.glob("cache-*.pkl.zst")) + [local / "precompute_manifest.json"]
        assert len(files) >= 2 and all(p.stat().st_size < 100 * 1024 * 1024 for p in files)
        for i, p in enumerate(files):
            with open(p, "rb") as f:
                r = session.post(base, params={"path": f"{a.remote_root}/{name}/{p.name}"},
                                 files={"file": (p.name, f)}, timeout=300)
            if r.status_code != 200:
                raise RuntimeError(f"上传失败 {p}: {r.status_code} {r.text[:300]}")
            local_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            returned = r.json().get("sha256")
            assert local_sha == returned, f"SHA 不一致 {p}: {local_sha} != {returned}"
            report["uploads"].append({"split": split, "file": p.name, "size_bytes": p.stat().st_size,
                                      "sha256": local_sha})
            if (i + 1) % 5 == 0 or i + 1 == len(files):
                print(f"{split}: {i+1}/{len(files)} files uploaded", flush=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"UPLOAD_DONE {len(report['uploads'])} files -> {a.remote_root}; report={a.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
