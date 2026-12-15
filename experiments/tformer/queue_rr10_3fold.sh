#!/usr/bin/env bash
# 2026-12-09 03:42: `_ampscmx_rr10` tied on ssp126 (0.04602 vs 0.04599) ⇒ 3-fold confirm. Waits for queue_rrank126.sh.
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f "queue_rrank126.sh" >/dev/null; do sleep 60; done
for FOLD in ssp370 ssp585; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_rr10_cal364_s0
  systemd-run --user --scope --unit=climx-rr10-${FOLD} -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $FOLD \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 12 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --rrank 10 > outputs/tformer/logs/qfeat_${N}_${FOLD}.log 2>&1
  echo "$(date) $FOLD rc=$?"
done
