#!/usr/bin/env bash
# 2026-12-06: t13 donor-selection knobs with v2's q-strength 0.8 (t13 1.056 and qs1 1.0 both lost R95p/SDII/R10mm on
# ssp370). ssp370 first (the diagnostic fold), then ssp126, ssp585. After lane A's t13 ssp585.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaconf-t13-ssp585.scope || ! ls outputs/tformer/logs/confirm_analog_t13_ssp585.log >/dev/null 2>&1; do sleep 60; done
for fold in ssp370 ssp126 ssp585; do
  systemd-run --user --scope --unit=climx-anaconf-t13q08-$fold -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold $fold --gmt twobox-sm21 --workers 11 --q-strength 0.8 --pr-center 0.837 --pr-extra 0.21 --w-tau 2.962 --same-share 0.138 --same-tau 3.949 --hist-from 1880 --resid-tau 5.915 \
    > outputs/tformer/logs/confirm_analog_t13q08_${fold}.log 2>&1
done
