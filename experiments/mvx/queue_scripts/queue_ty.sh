#!/bin/bash
# Replaces queue_om2.sh after its tcpln launch. Order: occ-month, combo2+ty, combo2+tcpl+ty, recon dump tcpl+ty, tail Optuna.
# Gate: one more of my runs exited per launch, and the 5-min load < 26 (< 22 for tail).
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
MINE="$L/diag_hybv2_combo2xq_clt_s8.log $L/diag_combo2_tndtr_tcpl_s8.log $L/diag_recondump_tcpl_s8.log $L/diag_combo2_tcpln_s8.log $L/diag_combo2_om_s8.log $L/diag_combo2_ty_s8.log $L/diag_combo2_tcpl_ty_s8.log"
nexit() { grep -l "^exit" $MINE 2>/dev/null | wc -l; }
ld5() { awk '{print int($2)}' /proc/loadavg; }
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache"
go() {  # unit log args...
  local u=$1 log=$2; shift 2
  setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-$u-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh $u eval $* > $log 2>&1; echo \"exit \$?\" >> $log" >/dev/null 2>&1 < /dev/null &
}
wait_for() { until [ "$(nexit)" -ge "$1" ] && [ "$(ld5)" -lt "$2" ]; do sleep 30; done; }
# tcpln relaunch (killed at 20:14 by the old queue's stop): exits now = hybv2/tndtr_tcpl/recon set; need load only
until [ "$(ld5)" -lt 26 ]; do sleep 30; done; echo "[$(date +%T)] relaunch tcpln (load $(ld5), exited $(nexit))"
mv $L/diag_combo2_tcpln_s8.log $L/diag_combo2_tcpln_s8.killed2.log
go tcpln $L/diag_combo2_tcpln_s8.log $B --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only; sleep 600
if ! [ -s $L/diag_combo2_om_s8.log ]; then
  wait_for 2 26; echo "[$(date +%T)] launch occ-month (load $(ld5), exited $(nexit))"
  go om $L/diag_combo2_om_s8.log $B --occ-month --occ-year 0.55 --tvars direct; sleep 600
fi
wait_for 3 26; echo "[$(date +%T)] launch combo2+ty (load $(ld5), exited $(nexit))"
go ty $L/diag_combo2_ty_s8.log $B --occ-year 0.5 --tvars direct --ty; sleep 600
wait_for 4 26; echo "[$(date +%T)] launch combo2+tcpl+ty (load $(ld5), exited $(nexit))"
go tcplty $L/diag_combo2_tcpl_ty_s8.log $B --occ-year 0.5 --tvars direct --tcpl --ty; sleep 600
wait_for 5 26; echo "[$(date +%T)] launch recon dump tcpl+ty (load $(ld5), exited $(nexit))"
go recontcplty $L/diag_recondump_tcpl_ty_s8.log $B --occ-year 0.5 --tvars direct --tcpl --ty --target ssp370 --n-real 20 --dump-daily 2; sleep 600
wait_for 6 22; echo "[$(date +%T)] launch tail optuna (load $(ld5), exited $(nexit))"
SN=outputs/mvx/code_snap/optuna_20261130_182549
setsid nohup bash -c "OMP_NUM_THREADS=2 systemd-run --user --scope --unit=climx-mvx-opttail -p MemoryMax=30G nice -n 10 uv run python $SN/scripts/mvx_optuna.py run --block tail --n-trials 60 --workers 5 > outputs/mvx/optuna/tail_run.log 2>&1; echo \"exit \$?\" >> outputs/mvx/optuna/tail_run.log" >/dev/null 2>&1 < /dev/null &
echo "[$(date +%T)] queue done"
