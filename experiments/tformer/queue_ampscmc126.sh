#!/usr/bin/env bash
# 2026-12-08: `_ampscmc<M>` per-cell cross-scenario kappa (NEXT_STEPS_forced_change.md B v2), ssp126 screen vs _ampscmx 0.0460.
# M=10 ran separately (15:32); M=100 dropped (M=10 already gives cell kappa q10–q90 0.77–0.80, ±0.015). Waits for M=10.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-ampscmc10-ssp126.scope; do sleep 60; done
for M in 1; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmc${M}x_cal364_s0
  systemd-run --user --scope --unit=climx-ampscmc${M}-ssp126 -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold ssp126 \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 12 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --ampsc-cell $M > outputs/tformer/logs/qfeat_${N}_ssp126.log 2>&1
  echo "$(date) M=$M rc=$?"
done
