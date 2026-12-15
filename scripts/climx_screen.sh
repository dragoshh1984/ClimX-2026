#!/usr/bin/env bash
# Screen-then-confirm queue (user protocol, 2026-11-26): each new arm runs on the SCREEN fold (ssp126) first; only
# if it scores >= reference - GATE there does it get the other two folds. One heavy job at a time, each in its own
# systemd scope (MemoryHigh 120G / MemoryMax 140G); resource_watchdog.sh stops climx-* units if MemAvailable < 25 GB.
#
# Usage: scripts/climx_screen.sh <run_name> <unit_tag> -- <command with {FOLD} placeholder>
#   e.g. scripts/climx_screen.sh pangolin_qdm_shift_..._gmt3box2-20-1000_cal364_s0 gmt3 -- \
#          uv run python scripts/run_tformer.py eval ... --fold {FOLD} ... --workers 8
# Reference = qshift_gmtsm21_cal364 (best 3-fold LOSO since 2026-11-29; previous qshift_cal364, LB 0.0981). Resumable: folds with a score are skipped.
set -u
cd "$(dirname "$0")/.."
NAME=$1; TAG=$2; shift 2; [ "$1" = "--" ] && shift
CMD="$*"
REF=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0
SCREEN=ssp126; GATE=0.002
LOG=outputs/tformer/logs/screen.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
score() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['score'])" "outputs/tformer/runs/$1/$2/score_$2.json" 2>/dev/null; }
run_fold() {
  local f=$1
  [ -n "$(score "$NAME" "$f")" ] && return 0
  log "start $NAME $f"
  while [ -n "$(systemctl --user list-units --plain --no-legend 'climx-*' | grep -v "climx-$TAG")" ]; do sleep 60; done
  systemd-run --user --scope --unit="climx-$TAG-$f" -p MemoryHigh=120G -p MemoryMax=140G \
    bash -c "${CMD//\{FOLD\}/$f}" > "outputs/tformer/logs/screen_${NAME}_$f.log" 2>&1 || { log "FAILED $NAME $f"; return 1; }
  log "$NAME $f: $(score "$NAME" "$f") (ref $(score "$REF" "$f"))"
}
run_fold "$SCREEN" || exit 1
s=$(score "$NAME" "$SCREEN"); r=$(score "$REF" "$SCREEN")
if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) - float(sys.argv[3]) else 1)" "$s" "$r" "$GATE"; then
  log "PASS screen $NAME: $s vs ref $r (gate -$GATE) -> confirming on ssp370, ssp585"
  run_fold ssp370; run_fold ssp585
  log "CONFIRM done $NAME"
else
  log "ITERATE $NAME: $s vs ref $r on $SCREEN (gate -$GATE) -> diagnose and build the next version (do not drop)"
fi
