#!/usr/bin/env bash
# After the n729 confirmation: finer forced-distribution model (15 quantile levels incl. 0.5 %/99.5 % tails).
cd /home/babi/projects/ClimX-2026
P=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21
until grep -qE "(CONFIRM done|ITERATE|FAILED) ${P}_n729_cal364_s0" outputs/tformer/logs/screen.log; do sleep 60; done
until [ -f outputs/tformer/cache/qstats_ssp585_lv15.npy ]; do sleep 60; done
scripts/climx_screen.sh ${P}_lv15_cal364_s0 lv15 -- env CLIMX_QLEVELS=lv15 uv run python scripts/run_tformer.py eval --family qdm --variant region --fold {FOLD} --shift g+g2+gslow+co2+gaer+aer --cal364 --gmt-target sm21 --workers 14
