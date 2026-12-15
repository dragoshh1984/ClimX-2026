#!/usr/bin/env bash
# 2026-12-06: _ampscmdx v2 diagnostic on ssp370 after the rt ssp370 analog run frees a lane.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaabl-rt-ssp370.scope; do sleep 60; done
systemd-run --user --scope --unit=climx-ampd-ssp370 -p MemoryHigh=30G -p MemoryMax=40G env OMP_NUM_THREADS=4 nice -n 5 \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold ssp370 \
  --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
  --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 4 \
  --ampsc --ampsc-anchor mid --ampsc-extrap --ampsc-dev > outputs/tformer/logs/qfeat_pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmdx_cal364_s0_ssp370.log 2>&1
