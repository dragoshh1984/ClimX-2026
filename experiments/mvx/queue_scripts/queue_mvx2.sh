#!/bin/bash
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-mvx-qse.scope; do sleep 15; done
systemd-run --user --scope --unit=climx-mvx-q2 -p MemoryMax=30G nice -n 10 bash -c '
pk(){ echo "exit $? peak $(cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.peak)"; }
run(){ log=outputs/mvx/logs/$1.log; shift; uv run python scripts/run_mvx.py eval --fold ssp126 --cell-stride 8 --workers 4 "$@" > $log 2>&1; pk >> $log; }
run diag_hseq_qsn_s8 --arm hseq --marg qsn
run diag_qse_cdtr_s8 --marg qse --cdtr
run diag_qsn_s8 --marg qsn
'
