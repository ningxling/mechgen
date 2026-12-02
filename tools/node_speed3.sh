#!/usr/bin/env bash
LOG="${1:-/workspace/train_p.log}"
read b1 t1 < <(python3 -c "import re,time;s=open('$LOG').read();m=re.findall(r'batch(\d+)',s);print(m[-1] if m else 0, int(time.time()))")
sleep 90
read b2 t2 < <(python3 -c "import re,time;s=open('$LOG').read();m=re.findall(r'batch(\d+)',s);print(m[-1] if m else 0, int(time.time()))")
python3 -c "b1,b2,t1,t2=$b1,$b2,$t1,$t2;dt=t2-t1;db=b2-b1;print(f'batch {b1}->{b2} 用时{dt}s');print(f'每批 {dt/db:.2f}s 每epoch(140批) {140*dt/db/60:.1f}min' if db>0 else '无新batch(预热中)')"
echo "--- GPU ---"
/usr/local/corex/bin/ixsmi 2>/dev/null | grep -E 'MiB /' | head -1
echo "--- CPU% ---"
ps -eo pcpu,args | grep train_batched | grep -v grep | head -1 | awk '{print $1}'
echo "--- log ---"
grep -E '预载|ep[0-9]+ batch|ep[0-9]+ loss' "$LOG" | tail -4