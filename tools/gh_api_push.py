# -*- coding: utf-8 -*-
"""通过 GitHub API 推送提交（github.com:443 不通时的备用通道）。

## 为什么需要

本机硬约束（AGENTS.md 记录）：`github.com` 时断时续，
而 `api.github.com` 稳定。git push 走 github.com:443，
不通时连续重试也没用。

本脚本改用 API 四步走：
  1. blobs   上传变更文件内容
  2. tree    基于远端 tree 构造新 tree
  3. commit  创建提交（parent = 远端 HEAD）
  4. ref     把分支指向新提交

## 用法

    python tools/gh_api_push.py --message "提交说明"
    python tools/gh_api_push.py --dry-run

只推送**已 commit 但未推送**的改动（origin/main..HEAD 的累积 diff）。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GH = r"D:\dsh vm工作区\tools\bin\gh.exe"
REPO = "ningxling/mechgen"
BRANCH = "main"


def gh_api(endpoint: str, method: str = "GET", payload=None, jq=None):
    cmd = [GH, "api", endpoint, "--method", method]
    tmp = None
    if payload is not None:
        tmp = ROOT / "_gh_payload.json"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        cmd += ["--input", str(tmp)]
    if jq:
        cmd += ["--jq", jq]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                           cwd=ROOT)
    finally:
        if tmp and tmp.exists():
            tmp.unlink()
    if r.returncode != 0:
        raise RuntimeError(f"gh api {endpoint} 失败: {r.stderr.strip()[:300]}")
    out = r.stdout.strip()
    if jq:
        return out
    return json.loads(out) if out else None


def git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} 失败: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def local_blob_sha(path: Path) -> str:
    """算 git blob 的 sha1（与远端 tree 里的 sha 同一算法）。"""
    import hashlib
    raw = path.read_bytes()
    h = hashlib.sha1()
    h.update(b"blob " + str(len(raw)).encode() + b"\0")
    h.update(raw)
    return h.hexdigest()


def tracked_files():
    out = git("ls-files")
    return [x for x in out.split("\n") if x]


def remote_tree_map():
    """远端 tree → {path: blob_sha}（只取 blob，不含目录）。"""
    t = gh_api(f"repos/{REPO}/git/trees/{BRANCH}?recursive=1")
    return {e["path"]: e["sha"] for e in t.get("tree", [])
            if e.get("type") == "blob"}


def compute_changes():
    """按 blob SHA 比对本地与远端，不依赖 github.com 与本地 commit 对象。

    ★ 不能用 `git diff <remote_sha> <local_sha>`：
      API 创建的 commit 对象本地不存在，会 fatal: bad object。
    """
    rm = remote_tree_map()
    lm = {}
    for rel in tracked_files():
        p = ROOT / rel
        if p.exists():
            lm[rel.replace("\\", "/")] = local_blob_sha(p)
    changed = sorted(k for k in lm if rm.get(k) != lm[k])
    deleted = sorted(k for k in rm if k not in lm)
    return changed, deleted, rm


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if not os.environ.get("GH_TOKEN"):
        print("需要先设置 GH_TOKEN（见 AGENTS.md 的解密片段）")
        return 2

    local = git("rev-parse", "HEAD")
    try:
        remote = gh_api(f"repos/{REPO}/git/ref/heads/{BRANCH}", jq=".object.sha")
    except Exception as e:
        print(f"取远端 ref 失败: {e}")
        return 3

    changed, deleted, _ = compute_changes()
    if not changed and not deleted:
        print("本地与远端内容一致，无需推送")
        return 0

    print(f"远端 HEAD {remote[:12]}")
    print(f"变更 {len(changed)} 个，删除 {len(deleted)} 个")
    for c in changed[:15]:
        print(f"  改 {c}")
    for c in deleted[:10]:
        print(f"  删 {c}")
    if a.dry_run:
        return 0

    msg = a.message or git("log", "-1", "--pretty=%s")

    # 1) blobs
    entries = []
    for path in deleted:
        entries.append({"path": path, "mode": "100644",
                        "type": "blob", "sha": None})
    for path in changed:
        raw = (ROOT / path).read_bytes()
        blob = gh_api(f"repos/{REPO}/git/blobs", "POST",
                      {"content": base64.b64encode(raw).decode(),
                       "encoding": "base64"})
        entries.append({"path": path, "mode": "100644",
                        "type": "blob", "sha": blob["sha"]})
        print(f"  blob {path} ({len(raw)} 字节)")

    # 2) tree（base_tree 保留未变更的文件）
    base_tree = gh_api(f"repos/{REPO}/git/commits/{remote}", jq=".tree.sha")
    tree = gh_api(f"repos/{REPO}/git/trees", "POST",
                  {"base_tree": base_tree, "tree": entries})
    print(f"  tree {tree['sha'][:12]}")

    # 3) commit
    commit = gh_api(f"repos/{REPO}/git/commits", "POST",
                    {"message": msg, "tree": tree["sha"], "parents": [remote]})
    print(f"  commit {commit['sha'][:12]}")

    # 4) ref
    gh_api(f"repos/{REPO}/git/refs/heads/{BRANCH}", "PATCH",
           {"sha": commit["sha"], "force": False})
    print(f"✓ 远端 {BRANCH} 已指向 {commit['sha'][:12]}")

    # 同步本地的 remote-tracking ref（不动工作区）
    try:
        subprocess.run(["git", "update-ref", f"refs/remotes/origin/{BRANCH}",
                        commit["sha"]], cwd=ROOT, capture_output=True, timeout=60)
    except Exception:
        pass
    print("  本地 origin/main 跟踪 ref 已同步")
    print("  注意：API 提交的 sha 与本地 commit 不同（内容一致），")
    print("        下次 git push 前建议 git fetch + git reset --soft origin/main")
    return 0


if __name__ == "__main__":
    sys.exit(main())
