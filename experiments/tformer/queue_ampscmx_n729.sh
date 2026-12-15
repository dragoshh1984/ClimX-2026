#!/usr/bin/env bash
# 2026-12-09 05:25: `_ampscmx_n729` 3-fold. `_n729` on the older base gave +0.0004 3-fold (+ every fold, grows with warming);
# never combined with the current best `_ampscmx`. Waits for the ssp370 s0 control. ~3x render time per fold.
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f "queue_ref370_s0.sh" >/dev/null; do sleep 60; done
for FOLD in ssp126 ssp370 ssp585; do
  N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_n729_cal364_s0
  systemd-run --user --scope --unit=climx-n729-${FOLD} -p MemoryHigh=60G -p MemoryMax=80G env OMP_NUM_THREADS=4 nice -n 5 \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $FOLD \
    --shift "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4" \
    --shift-label "g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi" --cal364 --gmt-target sm21 --workers 12 \
    --ampsc --ampsc-anchor mid --ampsc-extrap --n-real 729 > outputs/tformer/logs/qfeat_${N}_${FOLD}.log 2>&1
  echo "$(date) $FOLD rc=$?"
done
