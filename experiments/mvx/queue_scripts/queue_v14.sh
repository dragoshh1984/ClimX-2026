#!/usr/bin/env bash
# v14 = v13 + G-dependent wet-amount spread; starts after the v13 queue process (incl. any confirm folds) has exited
cd /home/babi/projects/ClimX-2026
while pgrep -f queue_v13.sh >/dev/null; do sleep 60; done
scripts/climx_screen.sh wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_n337_cal364_s0 wgen14 -- uv run python scripts/run_wgen.py --fold {FOLD} --workers 7 --n-real 337 --occ runlength --amt bank --temp-bank --strat --qdm-target "'g+g2+gslow+co2+gaer+aer'" --qdm-pr-wet --rl-floor 1e-4 --pr-sdg
