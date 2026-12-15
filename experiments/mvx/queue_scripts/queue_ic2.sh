#!/usr/bin/env bash
cd /home/babi/projects/ClimX-2026
until grep -q "CONFIRM done pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.5_cal364_s0" outputs/tformer/logs/screen.log; do sleep 60; done
scripts/climx_screen.sh pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.2_cal364_s0 ic2 -- \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift "g+g2+gslow+co2+gaer+aer" --cal364 --gmt-target sm21 --ic-share 0.2 --workers 14
