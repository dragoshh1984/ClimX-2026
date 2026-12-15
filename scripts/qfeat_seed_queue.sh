#!/usr/bin/env bash
# Seed-pair queue (2026-12-02): gmtsm21 and allfeat at seed 1 on all three folds, exact pairs by seed.
# Starts after the dayfix / amp screens (waits for "end ampdg-ssp126" in the qfeat log). Launch rule: fewer than 2
# active climx-qf-* scopes, 5-min load < 20, > 60 GB available. Each run in its own capped scope.
# Usage: scripts/qfeat_seed_queue.sh [seed]
set -u
cd "$(dirname "$0")/.."
SEED=${1:-1}
LOG=outputs/tformer/logs/qfeat_queue.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
ENVS="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4"
BASE=g+g2+gslow+co2+gaer+aer
NEW="gfs+fpr+aerreg+aerb+hemi+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4"
wait_ok() {
  while :; do
    l=$(cut -d' ' -f2 /proc/loadavg); a=$(free -g | awk '/Mem:/{print $7}')
    n=$(systemctl --user list-units 'climx-qf-*' --state=active --no-legend | wc -l)
    python3 -c "import sys; sys.exit(0 if float('$l') < 20 and int('$a') > 60 and int('$n') < 2 else 1)" && return 0
    sleep 60
  done
}
# the other qfeat lanes do not count scopes before launching, so start only once they have all exited
until grep -q "end ampdg-ssp126" "$LOG" && ! pgrep -f "scripts/qfeat_queue.sh" >/dev/null; do sleep 120; done
job() {  # job <kind> <fold>
  local kind=$1 f=$2 spec label name unit
  if [ "$kind" = base ]; then spec=$BASE; label=$(echo $BASE | tr + -); else spec="$BASE+$NEW"; label="$(echo $BASE | tr + -)_allfeat"; fi
  name=pangolin_qdm_shift_${label}_gmtsm21_cal364_s$SEED
  [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ] && { log "skip $name $f (scored)"; return 0; }
  wait_ok
  unit="seed$SEED-$kind-$f"
  log "start $unit (load5 $(cut -d' ' -f2 /proc/loadavg), avail $(free -g | awk '/Mem:/{print $7}') G)"
  systemd-run --user --scope --unit="climx-qf-$unit" -p MemoryHigh=30G -p MemoryMax=40G \
    env $ENVS nice -n 10 uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $f \
    --shift "$spec" --shift-label "$label" --cal364 --gmt-target sm21 --workers 6 --seed $SEED \
    > "outputs/tformer/logs/qfeat_${name}_$f.log" 2>&1
  log "end $unit rc=$?"
}
# two serial sub-lanes (at most 2 scopes): base seeds on one, allfeat seeds on the other
( for f in ssp126 ssp370 ssp585; do job base $f; done ) &
sleep 120
( for f in ssp126 ssp370 ssp585; do job allfeat $f; done ) &
wait
log "seed queue s$SEED done"
