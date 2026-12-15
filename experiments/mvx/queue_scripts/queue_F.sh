#!/usr/bin/env bash
# analog v2: fix the late-century over-warming of arsen's GMT model on held-out ssp126 (+0.21 K 2071-2100).
cd /home/babi/projects/ClimX-2026
B='uv run python scripts/run_analog.py eval --fold {FOLD} --workers 14'
scripts/climx_screen.sh analog_lap1.5_n160_ms_gtb21_cal364_s0 analogtb -- $B --gmt twobox-sm21
scripts/climx_screen.sh analog_lap1.5_n160_ms_gsm21_cal364_s0 analogsm -- $B --gmt arsen-sm21
