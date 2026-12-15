#!/usr/bin/env bash
# Resource watchdog for heavy ClimX jobs (after the 2026-11-26 OOM freezes).
# Every 10 s: log MemAvailable, load, and the summed RSS of python processes to outputs/tformer/logs/resources.log.
# If MemAvailable < MIN_AVAIL_GB: log an ALERT and stop every systemd user unit named climx-* (the heavy jobs are
# launched as `systemd-run --user --scope --unit=climx-<name> -p MemoryHigh=... -p MemoryMax=...`), so the desktop
# never gets OOM-killed. Usage: nohup scripts/resource_watchdog.sh [MIN_AVAIL_GB] &
set -u
cd "$(dirname "$0")/.."
MIN=${1:-25}
LOG=outputs/tformer/logs/resources.log
while true; do
  avail=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
  load=$(cut -d' ' -f1 /proc/loadavg)
  pyrss=$(ps -eo rss,comm | awk '$2 ~ /python/ {s+=$1} END {printf "%d", s/1048576}')
  npy=$(pgrep -c python || true)
  echo "$(date +%T) avail ${avail}G load ${load} python ${npy} procs rss ${pyrss}G" >> "$LOG"
  if [ "$avail" -lt "$MIN" ]; then
    echo "$(date +%T) ALERT avail ${avail}G < ${MIN}G: stopping climx-* units" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'climx-*' | awk '{print $1}'); do
      systemctl --user stop "$u" && echo "$(date +%T) ALERT stopped $u" >> "$LOG"
    done
  fi
  sleep 10
done
