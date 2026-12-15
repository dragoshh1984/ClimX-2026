#!/bin/bash
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
B="--fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache"
go() { local u=$1 log=$2; shift 2
  setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-$u-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh $u eval $* > $log 2>&1; echo \"exit \$?\" >> $log" >/dev/null 2>&1 < /dev/null & }
echo "[$(date +%T)] launch tcpln+ty (load $(awk '{print $2}' /proc/loadavg))"
go tcplnty $L/diag_combo2_tcpln_ty_s8.log $B --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty
sleep 600
until [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 26 ]; do sleep 30; done
echo "[$(date +%T)] launch om oyd0.5 (load $(awk '{print $2}' /proc/loadavg))"
go om05 $L/diag_combo2_om05_s8.log $B --occ-month --occ-year 0.5 --tvars direct
