#!/usr/bin/env bash
# 3-fold follow-ups for SSP1-2.6 screens within 0.002 of the best (2026-12-02): _ampdg, _dfapi, _dfzero on SSP3-7.0 and
# SSP5-8.5. Serial; each launch waits for < 2 active climx-qf-* scopes, <= 1 qfeat_queue.sh lane alive, 5-min load < 20,
# > 60 GB available (check + launch under a lock). Dayfix arms wait for outputs/tformer/shift/dayfix_<fold>.npz.
# Usage: scripts/qfeat_followup.sh kind:fold ...   (kind in ampdg, dfapi, dfzero, dfzero0)
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/qfeat_queue.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
BASE=g+g2+gslow+co2+gaer+aer
NEW="gfs+fpr+aerreg+aerb+hemi+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4"
gate_ok() {
  local l a n q
  l=$(cut -d' ' -f2 /proc/loadavg); a=$(free -g | awk '/Mem:/{print $7}')
  n=$(systemctl --user list-units 'climx-qf-*' --state=active --no-legend | wc -l)
  q=$(pgrep -fc "^bash scripts/qfeat_queue.sh")
  python3 -c "import sys; sys.exit(0 if float('$l') < 20 and int('$a') > 60 and int('$n') < 2 and int('$q') <= 1 else 1)"
}
for job in "$@"; do
  kind=${job%%:*} f=${job##*:}
  case $kind in ampdg) extra="--amp" ;; ampdgT) extra="--amp --amp-vars temp" ;; dfapi) extra="--dayfix api" ;; dfzero) extra="--dayfix zero" ;;
                dfzero0) extra="--dayfix zero0" ;; seedbase*|seedallfeat*) extra="" ;;
                *) log "followup: unknown kind $kind"; continue ;; esac
  spec=$BASE label=$(echo $BASE | tr + -) seed=0 tag="_$kind"
  case $kind in   # seed pairs: seedbase<N> = gmtsm21 at seed N, seedallfeat<N> = allfeat at seed N
    seedbase*) seed=${kind#seedbase} tag="" ;;
    seedallfeat*) seed=${kind#seedallfeat} tag="" spec="$BASE+$NEW" label="$label"_allfeat ;;
  esac
  name=pangolin_qdm_shift_${label}_gmtsm21${tag}_cal364_s$seed
  [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ] && { log "skip $name $f (scored)"; continue; }
  if [ "${kind#ampdg}" = "$kind" ] && [ "${kind#seed}" = "$kind" ]; then
    until [ -f "outputs/tformer/shift/dayfix_$f.npz" ] && ! pgrep -f "qshift_dayfix_fit.py --fold $f" >/dev/null; do sleep 120; done
  fi
  exec 9>outputs/tformer/logs/.qfeat_launch.lock
  while :; do
    flock 9
    if gate_ok; then
      log "start $kind-$f (load5 $(cut -d' ' -f2 /proc/loadavg), avail $(free -g | awk '/Mem:/{print $7}') G)"
      systemd-run --user --scope --unit="climx-qf-$kind-$f" -p MemoryHigh=30G -p MemoryMax=40G \
        env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 uv run python scripts/run_tformer.py \
        eval --family qdm --variant region --fold $f --shift "$spec" --shift-label "$label" --cal364 --gmt-target sm21 \
        --workers 6 --seed $seed $extra \
        > "outputs/tformer/logs/qfeat_${name}_$f.log" 2>&1 &
      pid=$!
      sleep 30          # scope registered before the lock is released
      flock -u 9
      wait $pid
      log "end $kind-$f rc=$?"
      break
    fi
    flock -u 9
    sleep 60
  done
done
log "followup done: $*"
