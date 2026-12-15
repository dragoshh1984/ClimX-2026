#!/bin/bash
# Spare cores while submission phases 1-3 simulate (7 workers each): _tcpln+_tyx2 when 5-min load < 22.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs/diag_combo2_tcpln_tyx2_s8.log
until [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 22 ]; do sleep 30; done
[ -f $L ] && mv $L ${L%.log}.pre_restart.log
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-tcplntyx2-$(date +%H%M) -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh tcplntyx2 eval --fold ssp126 --cell-stride 8 --workers 4 --marg qse --marg-pr qsnk90i --qsn-k 90 --occ mc3 --occ-year-dry --ptl --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only > $L 2>&1; echo \"exit \$?\" >> $L" >/dev/null 2>&1 < /dev/null &
echo "[$(date +%T)] launched tcpln+tyx2 (load $(awk '{print $2}' /proc/loadavg))"
