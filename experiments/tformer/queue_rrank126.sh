#!/usr/bin/env bash
# 2026-12-09 03:10: `_rr<K>` reduced-rank forced change (NEXT_STEPS_forced_change.md A) on top of `_ampscmx`, ssp126 screen
# vs 0.0460. Waits for the _ampscmc 3-fold queue (CPU lane). K grid fixed a priori: 10 (aggressive), 40 (mild).
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f "queue_ampscmc_3fold.sh" >/dev/null; do sleep 60; done
for K in 10 40; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_rr${K}_cal364_s0
  systemd-run --user --scope --unit=climx-rr${K}-ssp126 -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold ssp126 \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 12 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --rrank $K > outputs/tformer/logs/qfeat_${N}_ssp126.log 2>&1
  echo "$(date) K=$K rc=$?"
done
