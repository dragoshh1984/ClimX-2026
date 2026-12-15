#!/usr/bin/env bash
# One capped qfeat job, launched only when < 2 climx-qf-* scopes are active, at most one qfeat_queue.sh lane is alive
# (those lanes launch without counting scopes), 5-min load < 20 and > 60 GB available.
# Usage: scripts/qfeat_one.sh <unit> <logfile> <cmd...>
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/qfeat_queue.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
unit=$1 lf=$2; shift 2
while :; do
  l=$(cut -d' ' -f2 /proc/loadavg); a=$(free -g | awk '/Mem:/{print $7}')
  n=$(systemctl --user list-units 'climx-qf-*' --state=active --no-legend | wc -l)
  q=$(pgrep -fc "^bash scripts/qfeat_queue.sh")
  python3 -c "import sys; sys.exit(0 if float('$l') < 20 and int('$a') > 60 and int('$n') < 2 and int('$q') <= 1 else 1)" && break
  sleep 60
done
log "start $unit (load5 $l, avail $a G)"
systemd-run --user --scope --unit="climx-qf-$unit" -p MemoryHigh=${QF_MEMHIGH:-30G} -p MemoryMax=${QF_MEMMAX:-40G} \
  env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 "$@" > "$lf" 2>&1
log "end $unit rc=$?"
