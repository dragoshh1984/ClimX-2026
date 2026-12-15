#!/usr/bin/env bash
# 2026-12-06: single-knob ablations from analog v2 toward the Optuna-top direction, on ssp370 (the fold where t13/t24
# lose R95p/SDII/R10mm). Lane B, after t24 ssp126. Then the same arms on ssp126.
set -u
cd /home/babi/projects/ClimX-2026
while ! ls outputs/tformer/logs/confirm_analog_t24_ssp126.log >/dev/null 2>&1 || systemctl --user is-active --quiet climx-anaconf-t24-ssp126.scope; do sleep 60; done
ARMS=("hf --hist-from 1880" "same --same-share 0.1 --same-tau 4" "wtau --w-tau 2.8" "prc --pr-center 0.85" "rt --resid-tau 6")
for fold in ssp370 ssp126; do
  for arm in "${ARMS[@]}"; do
    tag=${arm%% *}; args=${arm#* }
    systemd-run --user --scope --unit=climx-anaabl-$tag-$fold -p MemoryHigh=60G -p MemoryMax=72G \
      uv run python scripts/run_analog.py eval --fold $fold --gmt twobox-sm21 --workers 11 $args \
      > outputs/tformer/logs/ablate_analog_${tag}_${fold}.log 2>&1
  done
done
