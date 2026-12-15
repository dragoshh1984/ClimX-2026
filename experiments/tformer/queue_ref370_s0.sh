#!/usr/bin/env bash
# 2026-12-09 05:02: `_ampscmx` s0 on ssp370 (missing; only s1 exists) — same-seed control for `_rr10` (hard 0.0589 vs s1 0.0628).
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f "queue_rr10_3fold.sh" >/dev/null; do sleep 60; done
N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_cal364_s0
systemd-run --user --scope --unit=climx-ref-ssp370-s0 -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold ssp370 \
  --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
  --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 12 \
  --ampsc --ampsc-anchor mid --ampsc-extrap > outputs/tformer/logs/qfeat_${N}_ssp370.log 2>&1
echo "$(date) rc=$?"
