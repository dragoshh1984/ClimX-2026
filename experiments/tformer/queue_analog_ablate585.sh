#!/usr/bin/env bash
# 2026-12-06: single-knob ablations from analog v2 on ssp585 (where t13q08/t24 lose wet intensity). Lane A, parallel
# to queue_analog_ablate.sh (ssp370 → ssp126). hf skipped (inert).
set -u
cd /home/babi/projects/ClimX-2026
ARMS=("wtau --w-tau 2.8" "same --same-share 0.1 --same-tau 4" "prc --pr-center 0.85" "rt --resid-tau 6")
for arm in "${ARMS[@]}"; do
  tag=${arm%% *}; args=${arm#* }
  systemd-run --user --scope --unit=climx-anaabl-$tag-ssp585 -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold ssp585 --gmt twobox-sm21 --workers 11 $args \
    > outputs/tformer/logs/ablate_analog_${tag}_ssp585.log 2>&1
done
