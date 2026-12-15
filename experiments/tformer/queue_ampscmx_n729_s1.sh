#!/usr/bin/env bash
# 2026-12-09 11:50: `_n729_ampscmx` seed 1, 3 folds — second reference seed at 729 to compare with idxfit v8 (3 seeds,
# 0.14851 ± 0.00002 vs ref s0 0.14844). Waits for the n729 SSP2-4.5 build (CPU lane).
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-submit-n729.scope; do sleep 60; done
for FOLD in ssp126 ssp370 ssp585; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_n729_ampscmx_cal364_s1
  systemd-run --user --scope --unit=climx-n729s1-${FOLD} -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $FOLD --seed 1 \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 20 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --n-real 729 > outputs/tformer/logs/qfeat_${N}_${FOLD}.log 2>&1
  echo "$(date) $FOLD rc=$?"
done
