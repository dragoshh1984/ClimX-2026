#!/usr/bin/env bash
cd /home/babi/projects/ClimX-2026
scripts/climx_screen.sh wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6s_dzm_wm1_jc0.1m0_n337_cal364_s0 wgen22 -- uv run python scripts/run_wgen.py --fold {FOLD} --workers 7 --n-real 337 --occ runlength --amt bank --temp-bank --strat --qdm-target "'g+g2+gslow+co2+gaer+aer'" --qdm-pr-wet --rl-floor 1e-4 --pr-sdg --bank-kernel 0.6 --bank-systematic --drizzle-draw --qstat-drizzle-mean --wet-margin 1 --pr-jensen 0.1 --pr-jensen-min 0
