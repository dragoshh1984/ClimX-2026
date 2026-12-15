#!/usr/bin/env bash
# After the rg control: screen the shared-early-years arm (ic-share 0.5) on top of the gmtsm21 best.
cd /home/babi/projects/ClimX-2026
until grep -q "CONFIRM done pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-rg_gmtsm21_cal364_s0" outputs/tformer/logs/screen.log; do sleep 60; done
scripts/climx_screen.sh pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.5_cal364_s0 ic -- \
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift "g+g2+gslow+co2+gaer+aer" --cal364 --gmt-target sm21 --ic-share 0.5 --workers 14
