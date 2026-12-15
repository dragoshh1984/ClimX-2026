#!/usr/bin/env bash
# After the perfect-GMT oracle queue: screen the sm21-target Ghat arm (ssp126, then 370/585 if within 0.002 of the best).
cd /home/babi/projects/ClimX-2026
until grep -q "ssp585:" outputs/tformer/logs/ogmt.log 2>/dev/null; do sleep 60; done
scripts/climx_screen.sh pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0 gmtsm21 -- \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift "g+g2+gslow+co2+gaer+aer" --cal364 --gmt-target sm21 --workers 14
