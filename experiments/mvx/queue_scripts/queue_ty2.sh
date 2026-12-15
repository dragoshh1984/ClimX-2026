#!/bin/bash
# _ty v2 on the tcpln base: tcpln+ty2 then tcpln+tyx2, each after one more of my runs exits and 5-min load < 26.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
MINE="$L/diag_combo2_tcpl_ty_s8.log $L/diag_combo2_tcpln_ty_s8.log $L/diag_combo2_tcpln_tyx_s8.log $L/diag_combo2_om05_s8.log $L/diag_hyb3_cla_tcpln_s8.log"
nexit() { grep -l "^exit" $MINE 2>/dev/null | wc -l; }
ld5() { awk '{print int($2)}' /proc/loadavg; }
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only"
go() { local u=$1 log=$2; shift 2
  setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-$u-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh $u eval $* > $log 2>&1; echo \"exit \$?\" >> $log" >/dev/null 2>&1 < /dev/null & }
until [ "$(nexit)" -ge 1 ] && [ "$(ld5)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch tcpln+ty2 (load $(ld5), exited $(nexit))"
go tcplnty2 $L/diag_combo2_tcpln_ty2_s8.log $B --ty; sleep 600
until [ "$(nexit)" -ge 2 ] && [ "$(ld5)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch tcpln+tyx2 (load $(ld5), exited $(nexit))"
go tcplntyx2 $L/diag_combo2_tcpln_tyx2_s8.log $B --ty --ty-max-only
echo "[$(date +%T)] queue done"
