#!/bin/bash
# Resume after the 2026-11-30 22:10 restart. Gate: 5-min load < 22 (PC stays responsive), >= 10 min between launches.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
ld5() { awk '{print int($2)}' /proc/loadavg; }
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only"
go() { local u=$1 log=$2; shift 2
  [ -f "$log" ] && mv "$log" "${log%.log}.pre_restart.log"
  setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-$u-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh $u eval $* > $log 2>&1; echo \"exit \$?\" >> $log" >/dev/null 2>&1 < /dev/null &
  echo "[$(date +%T)] launch $u (load $(ld5))"; }
gate() { sleep 600; until [ "$(ld5)" -lt 22 ]; do sleep 30; done; }
go tcplnty2 $L/diag_combo2_tcpln_ty2_s8.log $B --ty
gate; go tcplntyx2 $L/diag_combo2_tcpln_tyx2_s8.log $B --ty --ty-max-only
gate; go hyb3 $L/diag_hyb3_cla_tcpln_s8.log --fold ssp126 --arm hyb --marg qse --xq --marg-pr qsnk90i --qsn-k 90 --tvars direct --occ mc3 --occ-year 0.5 --occ-year-dry --ptl --clt --cla --tcpl --tcpl-min-only --cell-stride 8 --cloud-stride 4 --workers 6
until grep -q "^exit" $L/diag_combo2_tcpln_ty2_s8.log 2>/dev/null; do sleep 30; done
until [ "$(ld5)" -lt 22 ]; do sleep 30; done
go tcplnty2n200 $L/diag_combo2_tcpln_ty2_n200_s8.log $B --ty --n-real 200
echo "[$(date +%T)] queue done"
