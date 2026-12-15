#!/usr/bin/env bash
# 2026-12-06: _ampscmDx passed the ssp126 screen (0.0459 vs 0.0460) -> ssp370, ssp585.
set -u
cd /home/babi/projects/ClimX-2026
for f in ssp370 ssp585; do
  systemd-run --user --scope --unit=climx-ampD-$f -p MemoryHigh=30G -p MemoryMax=40G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $f \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 4 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --ampsc-dev sq > outputs/tformer/logs/qfeat_pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmDx_cal364_s0_$f.log 2>&1
done
