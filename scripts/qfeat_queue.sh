#!/usr/bin/env bash
# Forcing/chemistry feature campaign (2026-12-02): gates -> analysis -> combined qshift arms, ONE heavy job at a time,
# each in its own capped scope (shared box: mvx jobs own the rest). Launch only when 1-min load < 20 and > 50 GB available.
# Usage: scripts/qfeat_queue.sh <step>...   steps: gateA gateB analysis dump126 dump126on370 dump126on585 dump370 allfeat gatedfeat
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/qfeat_queue.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
ENVS="OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4"
BASE=g+g2+gslow+co2+gaer+aer
NEW="gfs+fpr+aerreg+aerb+hemi+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4"
wait_ok() {
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg); a=$(free -g | awk '/Mem:/{print $7}')
    python3 -c "import sys; sys.exit(0 if float('$l') < 20 and int('$a') > 50 else 1)" && return 0
    sleep 60
  done
}
run() {  # run <unit> <logfile> <cmd...>
  local unit=$1 lf=$2; shift 2
  wait_ok
  log "start $unit (load $(cut -d' ' -f1 /proc/loadavg), avail $(free -g | awk '/Mem:/{print $7}') G)"
  systemd-run --user --scope --unit="climx-qf-$unit" -p MemoryHigh=30G -p MemoryMax=40G \
    env $ENVS nice -n 10 "$@" > "$lf" 2>&1
  local rc=$?
  log "end $unit rc=$rc peak $(systemctl --user show "climx-qf-$unit.scope" -p MemoryPeak 2>/dev/null | cut -d= -f2)"
  return $rc
}
arm() {  # arm <label> <spec>
  local label=$1 spec=$2
  for f in ssp126 ssp370 ssp585; do
    name=pangolin_qdm_shift_${label}_gmtsm21_cal364_s0
    [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ] && continue
    run "${label##*_}-$f" "outputs/tformer/logs/qfeat_${name}_$f.log" uv run python scripts/run_tformer.py eval --family qdm \
      --variant region --fold $f --shift "$spec" --shift-label "$label" --cal364 --gmt-target sm21 --workers 6 \
      || log "FAILED $name $f"
  done
}
for step in "$@"; do
  case $step in
    dump:*:*) IFS=: read -r _ f t <<< "$step"
              run "dump${f#ssp}on${t#ssp}" "outputs/tformer/logs/qfeat_dump${f#ssp}on${t#ssp}.log" uv run python scripts/qshift_dump.py --fold $f --target $t ;;
    dfit:*) f=${step#dfit:}; o=${f#ssp}; D=outputs/smoke_runs/qshift_dump
            rec=$(for t in ssp126 ssp370 ssp585; do [ $t != $f ] && printf "%s," "$D/gmtsm21_${f}_on_${t}_step8_k16"; done)
            held=""; [ -d "$D/gmtsm21_${f}_on_${f}_step8_k16" ] && held="--heldout $D/gmtsm21_${f}_on_${f}_step8_k16"
            run "dfit$o" "outputs/tformer/logs/qfeat_dfit$o.log" uv run python scripts/qshift_dayfix_fit.py --fold $f --recon "${rec%,}" $held ;;
    farm:*:*) IFS=: read -r _ kind f <<< "$step"
              case $kind in dfapi) extra="--dayfix api" ;; dfzero) extra="--dayfix zero" ;; ampdg) extra="--amp" ;; esac
              name=pangolin_qdm_shift_$(echo $BASE | tr + -)_gmtsm21_${kind}_cal364_s0
              if [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ]; then log "skip $name $f (scored)"; else
              run "$kind-$f" "outputs/tformer/logs/qfeat_${name}_$f.log" uv run python scripts/run_tformer.py eval --family qdm \
                --variant region --fold $f --shift "$BASE" --cal364 --gmt-target sm21 --workers 6 $extra || log "FAILED $name $f"; fi ;;
    gateA) run gateA outputs/tformer/logs/qfeat_gateA.log uv run python scripts/shift_diag.py --gmt-target sm21 --cell-step 2 --tag featA \
             --specs g,g+gfs,g+fpr,g+ghgsep,g+aerreg,g+aerb,g+aerb500,g+aerb1500,g+hemi,g+ods,g+hfc,g+ch4,g+easo2,g+so2c,g+ccn,g+twg,g+ombc,g+aerreg+easo2+hemi,g+$NEW ;;
    gateB) run gateB outputs/tformer/logs/qfeat_gateB.log uv run python scripts/shift_diag.py --gmt-target sm21 --cell-step 2 --tag featB --ref $BASE \
             --specs g,$BASE+gfs,$BASE+fpr,$BASE+ghgsep,$BASE+aerreg,$BASE+aerb,$BASE+hemi,$BASE+ods,$BASE+hfc,$BASE+ch4,$BASE+easo2,$BASE+so2c,$BASE+ccn,$BASE+twg,$BASE+ombc,$BASE+$NEW ;;
    analysis) run analysis outputs/tformer/logs/qfeat_analysis.log uv run python scripts/shift_analysis.py ;;
    dump126) run dump126 outputs/tformer/logs/qfeat_dump126.log uv run python scripts/qshift_dump.py --fold ssp126 ;;
    dump126on370) run dump126on370 outputs/tformer/logs/qfeat_dump126on370.log uv run python scripts/qshift_dump.py --fold ssp126 --target ssp370 ;;
    dump126on585) run dump126on585 outputs/tformer/logs/qfeat_dump126on585.log uv run python scripts/qshift_dump.py --fold ssp126 --target ssp585 ;;
    dump370) run dump370 outputs/tformer/logs/qfeat_dump370.log uv run python scripts/qshift_dump.py --fold ssp370 ;;
    allfeat) arm g-g2-gslow-co2-gaer-aer_allfeat "$BASE+$NEW" ;;
    gatedfeat) codes=$(cat outputs/tformer/shift/gated_codes.txt 2>/dev/null)
               [ -z "$codes" ] && { log "gatedfeat: no gated codes (outputs/tformer/shift/gated_codes.txt empty)"; continue; }
               arm g-g2-gslow-co2-gaer-aer_gatedfeat "$BASE+$codes" ;;
    *) log "unknown step $step" ;;
  esac
done
log "queue done: $*"
