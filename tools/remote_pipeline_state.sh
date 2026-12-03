#!/usr/bin/env bash
if tmux has-session -t p3full 2>/dev/null; then echo PIPELINE_RUNNING; else echo PIPELINE_ABSENT; fi
LOG=/workspace/p3_full_pipeline.log
if [ -f "$LOG" ]; then
  grep -E 'PIPELINE_|ep[0-9]+ loss|Traceback|RuntimeError|Killed|ERROR' "$LOG" | tail -12
fi
LATEST=$(ls -1 /workspace/proj/data/p3_full128_b256/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1 || true)
if [ -n "$LATEST" ]; then echo "LATEST_CKPT=$(basename $LATEST)"; else echo LATEST_CKPT=; fi
/usr/local/corex/bin/ixsmi 2>/dev/null | grep -E 'MiB /' | head -1
cat /sys/fs/cgroup/memory.current 2>/dev/null
