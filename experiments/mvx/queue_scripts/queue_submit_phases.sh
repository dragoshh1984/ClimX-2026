#!/bin/bash
# mvx SSP2-4.5 submission: launch longitude phases 1-3 as soon as each phase cache is built (7 workers each).
cd /home/babi/projects/ClimX-2026
A="--fold ssp245 --workers 7 --n-real 50 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year 0.5 --occ-year-dry --ptl --tvars direct"
L=outputs/mvx/submit/logs
left="1 2 3"
while [ -n "$left" ]; do
  rest=""
  for k in $left; do
    if grep -q "^exit 0" $L/prep_p$k.log 2>/dev/null; then
      setsid nohup bash -c "systemd-run --user --scope --unit=climx-sub-p$k -p MemoryHigh=36G -p MemoryMax=44G nice -n 5 scripts/mvx_snap.sh sub_p$k eval $A --cache outputs/tformer/cache_p$k > $L/sub_p$k.log 2>&1; echo \"exit \$?\" >> $L/sub_p$k.log" >/dev/null 2>&1 < /dev/null &
      echo "[$(date +%T)] launched phase $k"
    elif grep -q "^exit [1-9]" $L/prep_p$k.log 2>/dev/null; then
      echo "[$(date +%T)] prep phase $k FAILED"
    else
      rest="$rest $k"
    fi
  done
  left=$rest; sleep 20
done
echo "[$(date +%T)] all phases launched"
