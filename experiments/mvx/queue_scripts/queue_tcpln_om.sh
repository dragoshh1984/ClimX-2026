#!/bin/bash
cd /home/babi/projects/ClimX-2026
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year 0.5 --occ-year-dry --ptl --latent-cache"
SM=/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/tasks/bjwagi0xn.output
ld() { awk '{print int($1)}' /proc/loadavg; }
sleep 300
until [ "$(ld)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch tcpln (load $(ld))"
nohup bash -c "systemd-run --user --scope --unit=climx-mvx-tcpln -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh tcpln eval $B --tvars direct --tcpl --tcpl-min-only > outputs/mvx/logs/diag_combo2_tcpln_s8.log 2>&1; echo \"exit \$?\" >> outputs/mvx/logs/diag_combo2_tcpln_s8.log" >/dev/null 2>&1 &
sleep 300
until grep -q "ssp126: \|Error" $SM 2>/dev/null; do sleep 30; done
if grep -q "Error\|Traceback" $SM; then echo "occ-month smoke FAILED"; exit 1; fi
until [ "$(ld)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch occ-month (load $(ld))"
B2="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-month --occ-year 0.55 --occ-year-dry --ptl --latent-cache"
systemd-run --user --scope --unit=climx-mvx-om -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh om eval $B2 --tvars direct > outputs/mvx/logs/diag_combo2_om_s8.log 2>&1; echo "exit $?" >> outputs/mvx/logs/diag_combo2_om_s8.log
echo done
