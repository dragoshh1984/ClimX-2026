#!/usr/bin/env bash
# 2026-12-06: _ampscmDx (kappa on region mean, kappa^2 on within-region deviation) screen on ssp126, after ampd ssp585.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-ampd-ssp585.scope; do sleep 60; done
systemd-run --user --scope --unit=climx-ampD-ssp126 -p MemoryHigh=30G -p MemoryMax=40G env OMP_NUM_THREADS=4 nice -n 5 \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold ssp126 \
  --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
  --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 4 \
  --ampsc --ampsc-anchor mid --ampsc-extrap --ampsc-dev sq > outputs/tformer/logs/qfeat_pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmDx_cal364_s0_ssp126.log 2>&1
