#!/usr/bin/env bash
# mvx step 0: base arm, then the gibbs dry-day variant (wet-spell persistence).
cd /home/babi/projects/ClimX-2026
B='uv run python scripts/run_mvx.py eval --fold {FOLD} --workers 8'
scripts/climx_screen.sh mvx_reg_llp_qsh_stat_n100_cal364_s0 mvx -- $B
scripts/climx_screen.sh mvx_reg_llp_qsh_stat_dg_n100_cal364_s0 mvxdg -- $B --dry gibbs
