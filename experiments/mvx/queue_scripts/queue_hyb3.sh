#!/bin/bash
# hyb v3 (_cla on the tcpln base, _clt for pr) after om05 has launched, one more of my runs has exited, 5-min load < 26.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
MINE="$L/diag_combo2_tcpl_ty_s8.log $L/diag_recondump_tcpl_ty_s8.log $L/diag_combo2_tcpln_ty_s8.log $L/diag_combo2_tcpln_tyx_s8.log"
nexit() { grep -l "^exit" $MINE 2>/dev/null | wc -l; }
until [ -s $L/diag_combo2_om05_s8.log ] && [ "$(nexit)" -ge 1 ] && [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch hyb v3 (load $(awk '{print $2}' /proc/loadavg), exited $(nexit))"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-hyb3-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh hyb3 eval --fold ssp126 --arm hyb --marg qse --xq --marg-pr qsnk90i --qsn-k 90 --tvars direct --occ mc3 --occ-year 0.5 --occ-year-dry --ptl --clt --cla --tcpl --tcpl-min-only --cell-stride 8 --cloud-stride 4 --workers 6 > $L/diag_hyb3_cla_tcpln_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_hyb3_cla_tcpln_s8.log" >/dev/null 2>&1 < /dev/null &
