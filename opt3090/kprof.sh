#!/bin/bash
# usage: kprof.sh <tag>  -> nsys profile of prof.jsonl, per-token kernel table over last 1.5 s
cd ~/photon-opt
NSYS=~/nvtools/root/opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys
$NSYS profile --trace=cuda --cuda-graph-trace=node -o prof_$1 -f true ~/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/.build/photon-core serve-internal 40000 8 cuda < prof.jsonl > /dev/null 2>&1
$NSYS export -t sqlite -f true -o prof_$1.sqlite prof_$1.nsys-rep >/dev/null 2>&1
python3 - prof_$1.sqlite "${2:-25}" <<'PY'
import sqlite3, sys
db=sqlite3.connect(sys.argv[1]); top=int(sys.argv[2])
end=db.execute("select max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]; t0=end-1_500_000_000
ntok=db.execute("select count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 and bytes=800232 and start>?",(t0,)).fetchone()[0]
tot=db.execute("select sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL where start>?",(t0,)).fetchone()[0]
print(f"tokens {ntok}  kernel time/token {tot/ntok/1e3:.0f} us")
q="""select s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,count(*),sum(k.end-k.start),avg(k.end-k.start)
from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.start>? group by 1,2,3,4,5,6 order by 8 desc limit ?"""
for name,gx,gy,gz,bx,by,n,sm,avg in db.execute(q,(t0,top)):
    print(f"{sm/ntok/1e3:7.1f}us/tok {n/ntok:6.1f}x avg {avg/1e3:6.2f}us grid({gx},{gy},{gz}) blk({bx},{by}) {name[:50]}")
PY
