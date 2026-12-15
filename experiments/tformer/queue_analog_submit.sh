#!/usr/bin/env bash
# 2026-12-05: after the analog v2b SSP1-2.6 screen frees its cores, render analog v2 (_gtb21) for SSP2-4.5 (pr source of
# the field-level hybrid), then assemble the hybrid file with the submitted arm's temperature columns.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-analogsm-ssp126.scope; do sleep 60; done
T=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-gfs-fpr-aerb-ghgsep-ods-ccn-easo2-hfc-so2c-twg-ombc-ch4_gmtsm21_ampscm_cal364_s0
systemd-run --user --scope --unit=climx-anasub-ssp245 -p MemoryHigh=60G -p MemoryMax=72G \
  uv run python scripts/analog_submit.py --gmt twobox-sm21 --workers 10 --hybrid-temp "$T"
