#!/usr/bin/env bash
# After the calendar confirmation: (a) build the qshift_cal364 submission files (no upload; that is done by hand
# after checks) and (b) covariate-shift importance-weighting arms on qshift, all _cal364, 3 folds:
#   iw-a0.5, iw-a1     shift ridge rows weighted by the density ratio ** alpha (inner lambda tasks weighted too)
#   iwdraw-a0.5, -a1   pangolin donor kernel tilted by the density ratio ** alpha
# Lane A starts with the submission build, lane B runs IW arms; lane A joins the IW arms after the build. Resumable.
set -u
cd "$(dirname "$0")/.."
SPEC="g+g2+gslow+co2+gaer+aer"
LOG=outputs/tformer/logs/iw.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
until grep -q "cal done" outputs/tformer/logs/cal.log 2>/dev/null; do sleep 60; done
build() {
  local name="pangolin_qdm_shift_${SPEC//+/-}_cal364_s0"
  [ -f "outputs/tformer/submit/$name/submission_$name.parquet" ] && return
  log "build submission $name"
  uv run python scripts/tformer_submit.py --family qdm --variant region --shift "$SPEC" --shift-lam 30 --cal364 \
    --workers 14 > "outputs/tformer/logs/submit_$name.log" 2>&1 || { log "FAILED build $name"; return; }
  log "built $(grep -h 'wrote' outputs/tformer/logs/submit_$name.log | tail -1 | sed 's/^\[[0-9:]*\] //')"
}
JOBS=()
for f in ssp370 ssp126 ssp585; do for a in "--iw 0.5" "--iw 1" "--iwdraw 0.5" "--iwdraw 1"; do JOBS+=("$f|$a"); done; done
claim() {  # atomic job claim via mkdir
  for j in "${JOBS[@]}"; do
    local key; key=$(echo "$j" | tr ' |' '__')
    if mkdir "outputs/tformer/logs/.iw_claim_$key" 2>/dev/null; then echo "$j"; return; fi
  done
}
lane() {
  while true; do
    local j; j=$(claim); [ -z "$j" ] && return
    local f=${j%%|*} a=${j##*|}
    local tag; tag=$(echo "$a" | sed 's/--iwdraw /iwdraw-a/; s/--iw /iw-a/; s/\.0$//')
    local name="pangolin_qdm_shift_${SPEC//+/-}_${tag}_cal364_s0"
    [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ] && continue
    log "eval $name $f"
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" $a --cal364 \
      --workers 14 > "outputs/tformer/logs/iw_${name}_$f.log" 2>&1 || { log "FAILED $name $f"; continue; }
    grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/iw_${name}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
  done
}
rm -rf outputs/tformer/logs/.iw_claim_*
(build; lane) & lane & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "iw done"
