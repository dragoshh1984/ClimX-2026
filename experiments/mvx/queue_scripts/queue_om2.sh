#!/bin/bash
# Launch order under the 5-min load rule: tcpln (relaunch), then occ-month, then the tail Optuna block.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
MINE="$L/diag_hybv2_combo2xq_clt_s8.log $L/diag_combo2_tndtr_tcpl_s8.log $L/diag_recondump_tcpl_s8.log"
nexit() { grep -l "^exit" $MINE 2>/dev/null | wc -l; }
ld5() { awk '{print int($2)}' /proc/loadavg; }
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache"
until [ "$(nexit)" -ge 1 ] && [ "$(ld5)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch tcpln (5-min load $(ld5), exited $(nexit))"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-tcpln2 -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh tcpln eval $B --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only > $L/diag_combo2_tcpln_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_combo2_tcpln_s8.log" >/dev/null 2>&1 < /dev/null &
sleep 600
until [ "$(nexit)" -ge 2 ] && [ "$(ld5)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch occ-month (5-min load $(ld5), exited $(nexit))"
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-om -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh om eval $B --occ-month --occ-year 0.55 --tvars direct > $L/diag_combo2_om_s8.log 2>&1; echo \"exit \$?\" >> $L/diag_combo2_om_s8.log" >/dev/null 2>&1 < /dev/null &
sleep 600
until [ "$(nexit)" -ge 3 ] && [ "$(ld5)" -lt 22 ]; do sleep 30; done
echo "[$(date +%T)] launch tail optuna (5-min load $(ld5), exited $(nexit))"
SN=outputs/mvx/code_snap/optuna_20261130_182549
setsid nohup bash -c "OMP_NUM_THREADS=2 systemd-run --user --scope --unit=climx-mvx-opttail -p MemoryMax=30G nice -n 10 uv run python $SN/scripts/mvx_optuna.py run --block tail --n-trials 60 --workers 5 > outputs/mvx/optuna/tail_run.log 2>&1; echo \"exit \$?\" >> outputs/mvx/optuna/tail_run.log" >/dev/null 2>&1 < /dev/null &
echo "[$(date +%T)] queue done"
