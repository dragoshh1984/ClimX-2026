#!/usr/bin/env bash
# 2026-12-06: confirmation split into two lanes (replaces queue_analog_confirm.sh after t13 ssp126 was started by it).
# lane A: t13 ssp585 after the running t13 ssp370. lane B: t24 ssp585, ssp370, ssp126 after the qs1 ssp585 screen.
set -u
cd /home/babi/projects/ClimX-2026
lane() { # wait_unit tag "args" folds...
  local wait=$1 tag=$2 args=$3; shift 3
  while systemctl --user is-active --quiet $wait; do sleep 60; done
  for fold in "$@"; do
    systemd-run --user --scope --unit=climx-anaconf-$tag-$fold -p MemoryHigh=60G -p MemoryMax=72G \
      uv run python scripts/run_analog.py eval --fold $fold --gmt twobox-sm21 --workers 11 $args \
      > outputs/tformer/logs/confirm_analog_${tag}_${fold}.log 2>&1
  done
}
lane climx-anaconf-t13-ssp370.scope t13 "--q-strength 1.056 --pr-center 0.837 --pr-extra 0.21 --w-tau 2.962 --same-share 0.138 --same-tau 3.949 --hist-from 1880 --resid-tau 5.915" ssp585 &
lane climx-analog-qstrength1p0-585.scope t24 "--q-strength 0.857 --pr-center 0.817 --pr-extra 0.296 --w-tau 2.248 --same-share 0.06 --same-tau 2.785 --hist-from 1890 --resid-tau 6.823" ssp585 ssp370 ssp126 &
wait
