#!/bin/bash
# recon dump tcpln+ty2 on ssp370 after tcpln+ty2 has launched, one more of my runs exited, 5-min load < 26.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
MINE="$L/diag_combo2_tcpl_ty_s8.log $L/diag_combo2_tcpln_ty_s8.log $L/diag_combo2_om05_s8.log $L/diag_hyb3_cla_tcpln_s8.log"
nexit() { grep -l "^exit" $MINE 2>/dev/null | wc -l; }
until [ -s $L/diag_combo2_tcpln_ty2_s8.log ] && [ "$(nexit)" -ge 1 ] && [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch recon tcpln+ty2"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-recontcplnty2-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh recontcplnty2 eval --fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --target ssp370 --n-real 20 --dump-daily 2 > $L/diag_recondump_tcpln_ty2_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_recondump_tcpln_ty2_s8.log" >/dev/null 2>&1 < /dev/null &
