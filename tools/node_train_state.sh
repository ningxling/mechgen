#!/usr/bin/env bash
echo "=== train 进程 CPU/MEM ==="
ps -eo pid,pcpu,pmem,etime,comm,args 2>/dev/null | grep -E "train_batched|python3" | grep -v grep | head -5
echo "=== 日志最后修改 ==="
stat -c '%y' /workspace/train_128.log 2>/dev/null
date
echo "=== 进程栈(是否阻塞) ==="
PID=$(pgrep -f train_batched | head -1)
echo "PID=$PID"
cat /proc/$PID/status 2>/dev/null | grep -E "State|VmRSS"
echo "=== wchan(阻塞点) ==="
cat /proc/$PID/wchan 2>/dev/null; echo
echo "=== 线程数 ==="
ls /proc/$PID/task 2>/dev/null | wc -l
echo "=== GPU 进程 ==="
/usr/local/corex/bin/ixsmi 2>/dev/null | grep -A5 "Processes" | head -8