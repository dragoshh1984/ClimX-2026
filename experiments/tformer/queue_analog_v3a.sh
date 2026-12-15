#!/usr/bin/env bash
# 2026-12-06: analog v3a (v2 + same-share 0.1 / same-tau 4) SSP2-4.5 render + hybrid file, then the remaining ablations.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaabl-wtau-ssp126.scope; do sleep 60; done
systemd-run --user --scope --unit=climx-anasub-v3a -p MemoryHigh=60G -p MemoryMax=72G \
  uv run python scripts/analog_submit.py --gmt twobox-sm21 --workers 12 --same-share 0.1 --same-tau 4 --hybrid-temp "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-gfs-fpr-aerb-ghgsep-ods-ccn-easo2-hfc-so2c-twg-ombc-ch4_gmtsm21_ampscm_cal364_s0" \
  > outputs/tformer/logs/submit_analog_v3a.log 2>&1
for job in "prc ssp126 --pr-center 0.85" "rt ssp126 --resid-tau 6" "prc ssp585 --pr-center 0.85" "rt ssp585 --resid-tau 6"; do
  set -- $job; tag=$1; fold=$2; shift 2
  systemd-run --user --scope --unit=climx-anaabl-$tag-$fold -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold $fold --gmt twobox-sm21 --workers 11 "$@" \
    > outputs/tformer/logs/ablate_analog_${tag}_${fold}.log 2>&1
done
