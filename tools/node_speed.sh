#!/usr/bin/env bash
LOG=/workspace/train_128_t.log
b1=$(grep -oE 'batch[0-9]+' "$LOG" | tail -1 | tr -dc '0-9')
t1=$(date +%s)
sleep 90
b2=$(grep -oE 'batch[0-9]+' "$LOG" | tail -1 | tr -dc '0-9')
t2=$(date +%s)
echo "batch $b1 -> $b2  用时 $((t2-t1))s"
if [ -n "$b1" ] && [ -n "$b2" ] && [ "$b2" -gt "$b1" ]; then
  dt=$((t2-t1)); db=$((b2-b1))
  echo "每批 $(echo "scale=2; $dt/$db" | bc)s  每epoch(140批) $(echo "scale=0; 140*$dt/$db/60" | bc)min"
fi
echo "--- GPU ---"
/usr/local/corex/bin/ixsmi 2>/dev/null | grep -E 'MiB /' | head -1
echo "--- CPU% ---"
ps -eo pcpu,args | grep train_batched | grep -v grep | head -1 | awk '{print $1}'
echo "--- 最新日志 ---"
tail -3 "$LOG"