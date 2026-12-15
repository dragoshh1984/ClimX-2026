#!/usr/bin/env bash
# 2026-12-08 16:42: `_ampscmc10x` (−0.0001) and `_ampscmc1x` (−0.0004) passed the 0.002 ssp126 screen -> ssp370 + ssp585.
# Two lanes in parallel (M=10 lane, M=1 lane), 8 workers each; folds sequential within a lane.
set -u
cd /home/babi/projects/ClimX-2026
M=$1
for f in ssp370 ssp585; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmc${M}x_cal364_s0
  systemd-run --user --scope --unit=climx-ampscmc${M}-$f -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $f \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 8 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --ampsc-cell $M > outputs/tformer/logs/qfeat_${N}_$f.log 2>&1
  echo "$(date) M=$M $f rc=$?"
done
