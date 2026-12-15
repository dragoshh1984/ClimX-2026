#!/usr/bin/env bash
# Weather-layer arms on top of the best forced-response model (pangolin_qdm_shift, full predictor set):
#   doy        quantile change smooth in day of year (no month-boundary steps)
#   wet        explicit wet-day-fraction model (ridge on the same predictors) after the intensity mapping
#   doy,wet    both
#   doy,wet + histbase   the forum-748292 recipe literally: 1961-2014 historical base sequences
# Step 0 fits and caches the ridge models per fold (sequential), then two lanes render. Resumable.
set -u
cd "$(dirname "$0")/.."
SPEC="g+g2+gslow+co2+gaer+aer"
LOG=outputs/tformer/logs/render.log
mkdir -p outputs/tformer/logs
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
FOLDS=(ssp370 ssp126 ssp585)
for f in "${FOLDS[@]}"; do
  if [ -z "$(ls outputs/tformer/shift/models/wet_${SPEC}_${f}_n*.npz 2>/dev/null | grep -v _n300.npz)" ]; then
    log "shiftfit $f"
    uv run python scripts/run_tformer.py shiftfit --family qdm --variant region --fold "$f" --shift "$SPEC" \
      >> outputs/tformer/logs/render_shiftfit_$f.log 2>&1 || log "FAILED shiftfit $f"
  fi
done
ARMS=("doy|pangolin" "wet|pangolin" "doy,wet|pangolin" "doy,wet|histbase")
run_one() {  # render draws fold
  local render=$1 draws=$2 f=$3
  local suf; suf=$(echo "$render" | tr ',' '\n' | sort | sed 's/^/_/' | tr -d '\n')
  [ "$draws" = histbase ] && suf="${suf}_histbase"
  local name="pangolin_qdm_shift_${SPEC//+/-}${suf}_s0"
  if [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ]; then return; fi
  log "render $name $f"
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" \
    --render "$render" --draws "$draws" --workers 14 > "outputs/tformer/logs/render_${name}_$f.log" 2>&1 \
    || { log "FAILED $name $f"; return; }
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/render_${name}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
}
lane() {  # every other (arm, fold) job
  local i=0 parity=$1
  for f in "${FOLDS[@]}"; do for a in "${ARMS[@]}"; do
    if [ $((i % 2)) -eq "$parity" ]; then run_one "${a%%|*}" "${a##*|}" "$f"; fi
    i=$((i + 1))
  done; done
}
lane 0 & lane 1 & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "render done"
