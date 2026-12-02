#!/usr/bin/env bash
LOG=/workspace/train_b256.log
read b1 t1 < <(python3 -c "import re,time;s=open('$LOG').read();m=re.findall(r'batch(\d+)',s);print(m[-1] if m else 0, int(time.time()))")
for i in 1 2 3 4 5 6; do
  /usr/local/corex/bin/ixsmi 2>/dev/null | grep -E 'MiB /' | head -1 | awk -v i=$i '{print "util采样"i": "$NF" (prev col)"}'
  /usr/local/corex/bin/ixsmi 2>/dev/null | grep -oE '[0-9]+%' | head -1
  sleep 12
done
read b2 t2 < <(python3 -c "import re,time;s=open('$LOG').read();m=re.findall(r'batch(\d+)',s);print(m[-1] if m else 0, int(time.time()))")
python3 -c "b1,b2,t1,t2=$b1,$b2,$t1,$t2;dt=t2-t1;db=b2-b1;print(f'batch {b1}->{b2} 用时{dt}s');print(f'每批 {dt/db:.2f}s 每epoch(35批) {35*dt/db/60:.1f}min' if db>0 else '无新batch')"
tail -2 "$LOG"