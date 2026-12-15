#!/bin/bash
# tcpln+ty2 at n200 (seed 0) after the n100 tcpln+ty2 run has exited, 5-min load < 26.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
until grep -q "^exit" $L/diag_combo2_tcpln_ty2_s8.log 2>/dev/null && [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch tcpln+ty2 n200"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-tcplnty2n200-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh tcplnty2n200 eval --fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --n-real 200 > $L/diag_combo2_tcpln_ty2_n200_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_combo2_tcpln_ty2_n200_s8.log" >/dev/null 2>&1 < /dev/null &
