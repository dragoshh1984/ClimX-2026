#!/usr/bin/env bash
# Control for the `_fmncrt` flow gain: rank-Gaussianize the plain copula draw (no flow), temps only, seeds 0/1.
# Waits for the two `_ccop200` arms to finish (load cap), then launches both.
set -euo pipefail
cd /home/babi/projects/ClimX-2026
while systemctl --user list-units --plain --no-legend 'climx-mvx-ccop200*' | grep -q scope; do sleep 60; done
BASE="eval --fold ssp126 --cell-stride 8 --workers 6 --marg qse --marg-pr qsnk90i --qsn-k 90 --qsnk-h 1.09 --occ mc3 --occ-year-dry --ptl --ptl-p0 0.984 --ptl-scale 0.93 --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only --ty-gate 1.88 --ty-gate-scale --antithetic --n-real 100 --rank-eps temps"
for spec in "rket_n100:" "rket_n100_seed1:--seed 1"; do
  tag=${spec%%:*}; extra=${spec#*:}; L=outputs/mvx/logs/diag_combo4_${tag}_s8.log
  setsid nohup bash -c "systemd-run --user --scope --unit=climx-mvx-${tag}-$(date +%H%M) --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 -p MemoryHigh=35G -p MemoryMax=45G env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 scripts/mvx_snap.sh ${tag} $BASE $extra > $L 2>&1; echo \"exit \$?\" >> $L" >/dev/null 2>&1 < /dev/null &
done
