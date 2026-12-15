#!/usr/bin/env bash
# all-variable rank-only control, seed 1: starts when the dump8 persistence run finishes (load cap).
set -euo pipefail; cd /home/babi/projects/ClimX-2026
while systemctl --user list-units --plain --no-legend 'climx-mvx-dump8*' | grep -q scope; do sleep 60; done
L=outputs/mvx/logs/diag_combo4_rke_n100_seed1_s8.log
setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-rke_n100_seed1-\$(date +%H%M) --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 -p MemoryHigh=35G -p MemoryMax=45G env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 scripts/mvx_snap.sh rke_n100_seed1 eval --fold ssp126 --cell-stride 8 --workers 6 --marg qse --marg-pr qsnk90i --qsn-k 90 --qsnk-h 1.09 --occ mc3 --occ-year-dry --ptl --ptl-p0 0.984 --ptl-scale 0.93 --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only --ty-gate 1.88 --ty-gate-scale --antithetic --n-real 100 --rank-eps all --seed 1 > $L 2>&1; echo \"exit \$?\" >> $L" >/dev/null 2>&1 < /dev/null &
