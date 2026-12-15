#!/usr/bin/env bash
# New pipelines after the lv15 screen: analog (arsen-v7 structure). distemu is appended when its smoke passes.
cd /home/babi/projects/ClimX-2026
P=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21
until grep -qE "(CONFIRM done|ITERATE|FAILED) ${P}_lv15_cal364_s0" outputs/tformer/logs/screen.log; do sleep 60; done
scripts/climx_screen.sh analog_lap1.5_n160_ms_cal364_s0 analog -- uv run python scripts/run_analog.py eval --fold {FOLD} --workers 12
[ -f /tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/queue_distemu.cmd ] && \
  bash /tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/queue_distemu.cmd
