#!/usr/bin/env bash
# After the h1.5 confirmation: pr-only broad kernel (h v2), shrinkage, 3x realizations.
cd /home/babi/projects/ClimX-2026
P=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21
until grep -qE "(CONFIRM done|ITERATE|FAILED) ${P}_h1.5_cal364_s0" outputs/tformer/logs/screen.log; do sleep 60; done
BASE='uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift g+g2+gslow+co2+gaer+aer --cal364 --gmt-target sm21 --workers 14'
scripts/climx_screen.sh ${P}_prh1.5_cal364_s0 prh -- $BASE --pr-kernel-h 1.5
scripts/climx_screen.sh ${P}_shr0.9-0.8_cal364_s0 shr -- $BASE --shrink 0.9 0.8
scripts/climx_screen.sh ${P}_n729_cal364_s0 n729 -- $BASE --n-real 729
