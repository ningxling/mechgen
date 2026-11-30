# -*- coding: utf-8 -*-
"""检查点工具的对抗性测试。

回滚工具本身出错会**毁数据**，所以必须测安全属性：

  C1  save 拒绝覆盖已有检查点（检查点是保险，不能被静默替换）
  C2  restore 无 --yes 时拒绝执行
  C3  restore 检测 sha256 损坏并拒绝
  C4  restore 前自动给当前数据留保险
  C5  restore 后数据与检查点逐字节一致
  C6  log 追加不改旧行
  C7  数据目录不存在时不崩

用法：
    python probes/audit_checkpoint.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import checkpoint as CK

PASS = 0
FAIL = 0
ISSUES = []


def ok(n, d=""):
    global PASS
    PASS += 1
    print(f"  [OK] {n}" + (f"  {d}" if d else ""))


def bad(sev, n, d=""):
    global FAIL
    FAIL += 1
    ISSUES.append((sev, n, d))
    print(f"  [{sev}] {n}  {d}")


class Sandbox:
    """把工具的路径指到临时目录，避免动真实数据。"""
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.orig = (CK.ROOT, CK.DATA, CK.CKPT, CK.LOG)
        CK.ROOT = self.tmp
        CK.DATA = self.tmp / "data" / "flower"
        CK.CKPT = self.tmp / "data" / "checkpoints"
        CK.LOG = self.tmp / "experiments.jsonl"
        CK.DATA.mkdir(parents=True)
        for i in range(3):
            (CK.DATA / f"val-{i:05d}.jsonl.zst").write_bytes(
                bytes([i]) * (1024 + i))

    def close(self):
        CK.ROOT, CK.DATA, CK.CKPT, CK.LOG = self.orig
        shutil.rmtree(self.tmp, ignore_errors=True)


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---------------------------------------------------------------------------
def c1_no_overwrite():
    print("\n=== C1. save 拒绝覆盖 ===")
    sb = Sandbox()
    try:
        rc1 = CK.cmd_save(Args(name="ck1", stage="3", note="first"))
        rc2 = CK.cmd_save(Args(name="ck1", stage="3", note="second"))
        if rc1 == 0 and rc2 == 2:
            ok("第二次 save 被拒（返回 2）")
        else:
            bad("严重", "C1 覆盖未被拒", f"rc1={rc1} rc2={rc2}")
        man = json.loads((CK.CKPT / "ck1" / "manifest.json").read_text(encoding="utf-8"))
        if man["note"] == "first":
            ok("原检查点内容未被改动")
        else:
            bad("严重", "C1 原检查点被改了", man["note"])
    finally:
        sb.close()


def c2_restore_needs_yes():
    print("\n=== C2. restore 无 --yes 拒绝 ===")
    sb = Sandbox()
    try:
        CK.cmd_save(Args(name="ck1", stage="3", note=""))
        before = {p.name: p.read_bytes() for p in CK.DATA.iterdir()}
        (CK.DATA / "val-00000.jsonl.zst").write_bytes(b"CHANGED")
        rc = CK.cmd_restore(Args(name="ck1", yes=False))
        after = {p.name: p.read_bytes() for p in CK.DATA.iterdir()}
        if rc == 1 and before != after:
            ok("无 --yes 时拒绝且数据未被动")
        else:
            bad("严重", "C2 无 --yes 竟执行或改了数据", f"rc={rc}")
    finally:
        sb.close()


def c3_corrupt_detected():
    print("\n=== C3. 检查点损坏被检出 ===")
    sb = Sandbox()
    try:
        CK.cmd_save(Args(name="ck1", stage="3", note=""))
        # 篡改检查点里的一个文件
        target = CK.CKPT / "ck1" / "flower" / "val-00001.jsonl.zst"
        target.write_bytes(b"CORRUPTED")
        rc = CK.cmd_restore(Args(name="ck1", yes=True))
        if rc == 3:
            ok("sha256 不符 → 拒绝回滚（返回 3）")
        else:
            bad("严重", "C3 损坏未被检出", f"rc={rc}")
    finally:
        sb.close()


def c4_safety_backup():
    print("\n=== C4. restore 前自动留保险 ===")
    sb = Sandbox()
    try:
        CK.cmd_save(Args(name="ck1", stage="3", note=""))
        (CK.DATA / "val-00000.jsonl.zst").write_bytes(b"NEW_WORK")
        rc = CK.cmd_restore(Args(name="ck1", yes=True))
        safeties = [d for d in CK.CKPT.iterdir()
                    if d.name.startswith("_pre_restore_")]
        if rc == 0 and safeties:
            f = safeties[0] / "flower" / "val-00000.jsonl.zst"
            if f.exists() and f.read_bytes() == b"NEW_WORK":
                ok("回滚前的当前数据被完整保存")
            else:
                bad("严重", "C4 保险内容不对", "")
            # 保险备份必须本身可回滚（结构与正式检查点一致）
            rc2 = CK.cmd_restore(Args(name=safeties[0].name, yes=True))
            back = (CK.DATA / "val-00000.jsonl.zst").read_bytes()
            if rc2 == 0 and back == b"NEW_WORK":
                ok("保险备份本身可回滚（结构一致）")
            else:
                bad("严重", "C4 保险备份无法回滚", f"rc={rc2}")
        else:
            bad("严重", "C4 未留保险", f"rc={rc}, {len(safeties)} 个")
    finally:
        sb.close()


def c5_restore_exact():
    print("\n=== C5. 回滚后逐字节一致 ===")
    sb = Sandbox()
    try:
        CK.cmd_save(Args(name="ck1", stage="3", note=""))
        orig = {p.name: p.read_bytes() for p in CK.DATA.iterdir()}
        for p in CK.DATA.iterdir():
            p.write_bytes(b"GARBAGE")
        (CK.DATA / "extra.txt").write_text("x", encoding="utf-8")
        rc = CK.cmd_restore(Args(name="ck1", yes=True))
        now = {p.name: p.read_bytes() for p in CK.DATA.iterdir()}
        if rc == 0 and now == orig:
            ok(f"回滚后 {len(now)} 个文件逐字节一致，多余文件已清除")
        else:
            bad("严重", "C5 回滚结果不一致",
                f"rc={rc}, 差异 {[k for k in set(orig)|set(now) if orig.get(k)!=now.get(k)]}")
    finally:
        sb.close()


def c6_log_append():
    print("\n=== C6. log 追加不改旧行 ===")
    sb = Sandbox()
    try:
        CK.cmd_log(Args(stage="1", action="a1", result="r1",
                        verdict="pass", next="", note=""))
        first = CK.LOG.read_text(encoding="utf-8")
        CK.cmd_log(Args(stage="2", action="a2", result="r2",
                        verdict="fail", next="n2", note=""))
        second = CK.LOG.read_text(encoding="utf-8")
        if second.startswith(first) and len(second.strip().split("\n")) == 2:
            ok("追加写，旧行未变")
        else:
            bad("严重", "C6 旧行被改动", "")
        recs = [json.loads(x) for x in second.strip().split("\n")]
        if all("ts" in r and "git_commit" in r for r in recs):
            ok("每条都有时间戳与代码版本")
        else:
            bad("中", "C6 缺时间戳/版本", "")
    finally:
        sb.close()


def c7_missing_data():
    print("\n=== C7. 数据目录不存在不崩 ===")
    sb = Sandbox()
    try:
        shutil.rmtree(CK.DATA)
        rc = CK.cmd_save(Args(name="ck1", stage="3", note=""))
        if rc == 2:
            ok("数据缺失 → 返回 2，不崩")
        else:
            bad("中", "C7 数据缺失处理异常", f"rc={rc}")
        rc2 = CK.cmd_restore(Args(name="nonexistent", yes=True))
        if rc2 == 2:
            ok("检查点不存在 → 返回 2，不崩")
        else:
            bad("中", "C7 检查点缺失处理异常", f"rc={rc2}")
    finally:
        sb.close()


def main():
    print("=" * 70)
    print("检查点工具 对抗性测试")
    print("=" * 70)
    for fn in (c1_no_overwrite, c2_restore_needs_yes, c3_corrupt_detected,
               c4_safety_backup, c5_restore_exact, c6_log_append,
               c7_missing_data):
        try:
            fn()
        except Exception as e:
            bad("严重", f"{fn.__name__} 崩溃", f"{type(e).__name__}: {e}")
            traceback.print_exc()
    print("\n" + "=" * 70)
    print(f"{PASS} 项通过，{FAIL} 项失败")
    print("=" * 70)
    for sev, n, d in ISSUES:
        print(f"  [{sev}] {n}  {d}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
