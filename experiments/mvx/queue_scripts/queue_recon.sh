#!/bin/bash
# recon dump tcpl+ty after one of ty / hybv2 / tcplty exits and 5-min load < 26
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
nexit() { grep -l "^exit" $L/diag_combo2_ty_s8.log $L/diag_hybv2_combo2xq_clt_s8.log $L/diag_combo2_tcpl_ty_s8.log 2>/dev/null | wc -l; }
until [ "$(nexit)" -ge 1 ] && [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch recon tcpl+ty"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-recontcplty-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh recontcplty eval --fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --ty --target ssp370 --n-real 20 --dump-daily 2 > $L/diag_recondump_tcpl_ty_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_recondump_tcpl_ty_s8.log" >/dev/null 2>&1 < /dev/null &
