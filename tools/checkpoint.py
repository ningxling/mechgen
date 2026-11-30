# -*- coding: utf-8 -*-
"""检查点与实验记录：让每次改动可回滚、可追溯。

## 为什么需要（2026-12-01 用户要求）

今天踩过的坑：删旧数据时把备份一起删了，后来发现需要回滚**已经没有退路**。
数据 135 MB，留一份的成本几乎为零。

## 两件事

1. **检查点（checkpoint）**：破坏性重建之前，快照当前数据 + 记录代码版本
2. **实验记录（experiment log）**：每次试验追加一条结构化记录

## 检查点内容

    data/checkpoints/<name>/
        flower/            数据分片的完整副本
        manifest.json      代码 git commit + 每个分片的 sha256 + 参数 + 统计

## 实验记录

    experiments.jsonl      每行一条 JSON，追加写，不改旧行

字段：时间、阶段、动作、代码版本、数据版本、结果、结论、下一步

## 用法

    #建检查点（重跑前必做）
    python tools/checkpoint.py save --name before_h_norm --stage 3 \
        --note "接入 H 归一化之前"

    # 列出检查点
    python tools/checkpoint.py list

    # 回滚
    python tools/checkpoint.py restore --name before_h_norm

    # 记一次实验
    python tools/checkpoint.py log --stage 3 --action "H 归一化 val 验证" \
        --result "515/17652 步被归一化, Δ>=9 从 314 降到 134" \
        --verdict pass --next "接入 parse_chain 重跑全量"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flower"
CKPT = ROOT / "data" / "checkpoints"
LOG = ROOT / "experiments.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "no-git"


def git_dirty() -> bool:
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        return bool(r.stdout.strip())
    except Exception:
        return True


def _unique_dir(parent: Path, prefix: str) -> Path:
    """生成不存在的唯一目录名。

    ★ 不能只用 int(time.time())：同一秒内两次操作会撞名，
      导致 FileExistsError 崩溃（2026-12-01 对抗性测试 C4 抓到）。
    """
    parent.mkdir(parents=True, exist_ok=True)
    base = f"{prefix}{time.time_ns()}"
    p = parent / base
    i = 0
    while p.exists():
        i += 1
        p = parent / f"{base}_{i}"
    return p


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_manifest() -> Dict[str, Any]:
    if not DATA.exists():
        return {"exists": False}
    files = sorted(p for p in DATA.iterdir() if p.is_file())
    return {
        "exists": True,
        "n_files": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_of(p)}
                  for p in files},
    }


# ---------------------------------------------------------------------------
def cmd_save(a) -> int:
    name = a.name
    dest = CKPT / name
    if dest.exists():
        print(f"检查点已存在: {dest}")
        print("拒绝覆盖（检查点是回滚保险，不允许被静默替换）")
        return 2
    if not DATA.exists():
        print(f"数据目录不存在: {DATA}")
        return 2

    CKPT.mkdir(parents=True, exist_ok=True)
    tmp = CKPT / f"_tmp_{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    print(f"复制数据到检查点 {name} …")
    shutil.copytree(DATA, tmp / "flower")

    man = {
        "name": name,
        "created_at": _now(),
        "stage": a.stage,
        "note": a.note or "",
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "data": data_manifest(),
    }
    stats = DATA / "stats_parse.json"
    if stats.exists():
        try:
            man["stats"] = json.loads(stats.read_text(encoding="utf-8")).get("_total")
        except Exception:
            pass
    (tmp / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    # 原子就位
    tmp.rename(dest)
    mb = man["data"]["total_bytes"] / 1e6
    print(f"✓ 检查点已建: {dest}")
    print(f"  {man['data']['n_files']} 个文件, {mb:.1f} MB, commit={man['git_commit'][:12]}")
    if man["git_dirty"]:
        print("  ⚠ 工作区有未提交改动（检查点已记录此事实）")

    _append_log({"kind": "checkpoint", "stage": a.stage, "action": f"save:{name}",
                 "note": a.note or "", "git_commit": man["git_commit"],
                 "data_bytes": man["data"]["total_bytes"]})
    return 0


def cmd_list(a) -> int:
    if not CKPT.exists():
        print("还没有检查点")
        return 0
    rows = []
    for d in sorted(CKPT.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        mp = d / "manifest.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows.append((m["created_at"], d.name, m.get("stage"),
                     m["data"]["total_bytes"] / 1e6,
                     m.get("git_commit", "")[:12], m.get("note", "")))
    if not rows:
        print("还没有检查点")
        return 0
    print(f"{'时间':26} {'名称':24} {'阶段':>5} {'MB':>8} {'commit':13} 说明")
    for t, n, s, mb, c, note in sorted(rows):
        print(f"{t:26} {n:24} {str(s):>5} {mb:>8.1f} {c:13} {note}")
    return 0


def cmd_restore(a) -> int:
    src = CKPT / a.name
    if not src.exists():
        print(f"检查点不存在: {src}")
        return 2
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))

    print(f"准备回滚到检查点 {a.name}")
    print(f"  建于 {man['created_at']}  阶段 {man.get('stage')}")
    print(f"  代码 commit {man.get('git_commit','')[:12]}")
    if not a.yes:
        print("\n这会替换当前 data/flower。加 --yes 确认。")
        return 1

    # 先把当前数据存成临时检查点，避免回滚本身造成不可逆丢失
    # ★ 结构必须与正式检查点一致（flower/ 子目录 + manifest.json），
    #   否则这份「保险」无法用 restore 恢复，等于保险失效。
    #   （2026-12-01 对抗性测试 C4 抓到的 bug）
    safety = _unique_dir(CKPT, "_pre_restore_")
    if DATA.exists():
        print(f"先把当前数据存到 {safety.name} …")
        safety.mkdir(parents=True, exist_ok=True)
        shutil.copytree(DATA, safety / "flower")
        (safety / "manifest.json").write_text(json.dumps(
            {"name": safety.name, "created_at": _now(),
             "note": "回滚前自动保险", "git_commit": git_commit(),
             "data": data_manifest()}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    # 校验检查点数据完整性
    print("校验检查点 sha256 …")
    bad = []
    for fn, info in man["data"]["files"].items():
        p = src / "flower" / fn
        if not p.exists():
            bad.append(f"{fn} 缺失")
        elif sha256_of(p) != info["sha256"]:
            bad.append(f"{fn} sha256 不符")
    if bad:
        print("检查点已损坏，拒绝回滚:")
        for b in bad[:5]:
            print(f"  {b}")
        return 3

    # 链式替换
    old = _unique_dir(ROOT / "data", "_old_flower_")
    if DATA.exists():
        DATA.rename(old)
    shutil.copytree(src / "flower", DATA)
    if old.exists():
        shutil.rmtree(old)

    print(f"✓ 已回滚 data/flower 到 {a.name}")
    _append_log({"kind": "restore", "action": f"restore:{a.name}",
                 "git_commit": git_commit()})
    return 0


def _append_log(rec: Dict[str, Any]) -> None:
    rec.setdefault("ts", _now())
    rec.setdefault("git_commit", git_commit())
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cmd_log(a) -> int:
    rec = {
        "kind": "experiment",
        "stage": a.stage,
        "action": a.action,
        "result": a.result,
        "verdict": a.verdict,
        "next": a.next or "",
        "note": a.note or "",
        "git_dirty": git_dirty(),
    }
    _append_log(rec)
    print(f"✓ 已记录: [{a.verdict}] 阶段{a.stage} {a.action}")
    return 0


def cmd_show(a) -> int:
    if not LOG.exists():
        print("还没有实验记录")
        return 0
    lines = LOG.read_text(encoding="utf-8").strip().split("\n")
    for ln in lines[-a.n:]:
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("kind") == "experiment":
            print(f"{r.get('ts','')}  阶段{r.get('stage')}  "
                  f"[{r.get('verdict','')}]  {r.get('action','')}")
            if r.get("result"):
                print(f"    结果: {r['result']}")
            if r.get("next"):
                print(f"    下一步: {r['next']}")
        else:
            print(f"{r.get('ts','')}  {r.get('kind')}  {r.get('action','')}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="检查点与实验记录")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("save", help="建检查点")
    p.add_argument("--name", required=True)
    p.add_argument("--stage", default="")
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_save)

    p = sub.add_parser("list", help="列出检查点")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("restore", help="回滚到检查点")
    p.add_argument("--name", required=True)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_restore)

    p = sub.add_parser("log", help="记一次实验")
    p.add_argument("--stage", default="")
    p.add_argument("--action", required=True)
    p.add_argument("--result", default="")
    p.add_argument("--verdict", default="info",
                   choices=["pass", "fail", "info", "blocked"])
    p.add_argument("--next", default="")
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_log)

    p = sub.add_parser("show", help="看最近实验记录")
    p.add_argument("-n", type=int, default=15)
    p.set_defaults(fn=cmd_show)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
