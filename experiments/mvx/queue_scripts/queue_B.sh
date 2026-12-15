#!/usr/bin/env bash
# B + research-pass arms on the gmtsm21 best (ssp126 screens; 3 folds if within 0.002).
cd /home/babi/projects/ClimX-2026
N=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ic0.2_cal364_s0
until grep -qE "(CONFIRM done|ITERATE|FAILED) $N" outputs/tformer/logs/screen.log; do sleep 60; done
BASE='uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift g+g2+gslow+co2+gaer+aer --cal364 --gmt-target sm21 --workers 14'
P=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21
scripts/climx_screen.sh ${P}_ctr0.5_cal364_s0 ctr -- $BASE --center 0.5
scripts/climx_screen.sh ${P}_h1.5_cal364_s0 h15 -- $BASE --kernel-h 1.5
scripts/climx_screen.sh ${P}_shr0.9-0.8_cal364_s0 shr -- $BASE --shrink 0.9 0.8
scripts/climx_screen.sh ${P}_n729_cal364_s0 n729 -- $BASE --n-real 729
