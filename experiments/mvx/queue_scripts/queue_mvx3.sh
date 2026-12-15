#!/bin/bash
# replaces the rest of the climx-mvx-q2 chain once hseq-qsn has finished
cd /home/babi/projects/ClimX-2026
until grep -q "^exit" outputs/mvx/logs/diag_hseq_qsn_s8.log 2>/dev/null; do sleep 10; done
systemctl --user stop climx-mvx-q2.scope
while systemctl --user is-active --quiet climx-mvx-q2.scope; do sleep 3; done
pgrep -f "diag_qse_cdtr_s8\|--marg qse --cdtr" && echo "WARN cdtr still alive"
rm -f outputs/mvx/logs/diag_qse_cdtr_s8.log
systemd-run --user --scope --unit=climx-mvx-q3 -p MemoryMax=30G nice -n 10 bash -c '
pk(){ echo "exit $? peak $(cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.peak)"; }
run(){ log=outputs/mvx/logs/$1.log; shift; uv run python scripts/run_mvx.py eval --fold ssp126 --cell-stride 8 --workers 4 "$@" > $log 2>&1; pk >> $log; }
run diag_qse_txd_cdtr_s8 --marg qse --tvars direct --cdtr
run diag_qse_txd_mc2_s8 --marg qse --tvars direct --occ mc2
run diag_qsn_txd_s8 --marg qsn --tvars direct
'
