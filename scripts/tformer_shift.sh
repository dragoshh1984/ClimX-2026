#!/usr/bin/env bash
# Forced-response ("shift") campaign: Step 0 diagnosis -> rendered 3-fold LOSO eval of every chosen spec -> results.
# Resumable: the diagnosis is skipped if chosen_specs.txt exists; a spec/fold with a score json is skipped.
# Log: outputs/tformer/logs/shift.log
set -u
cd "$(dirname "$0")/.."
L=outputs/tformer/logs
if [ ! -f outputs/tformer/shift/chosen_specs.txt ]; then
  echo "[$(date +%T)] step0 diagnosis"
  uv run python scripts/shift_diag.py > "$L/shift_diag.log" 2>&1 || { echo "[$(date +%T)] FAILED diagnosis"; exit 1; }
  grep -E "held-out|chosen" "$L/shift_diag.log"
fi
while read -r spec; do
  [ -z "$spec" ] && continue
  tag=${spec//+/-}
  for f in ssp370 ssp126 ssp585; do
    out="outputs/tformer/runs/pangolin_qdm_shift_${tag}_s0/$f"
    if [ -f "$out/score_$f.json" ]; then echo "[$(date +%T)] skip $spec $f"; continue; fi
    echo "[$(date +%T)] shift eval $spec $f"
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$spec" \
      --workers 20 > "$L/shift_${tag}_${f}.log" 2>&1 \
      && tail -n 1 "$L/shift_${tag}_${f}.log" || echo "[$(date +%T)] FAILED shift $spec $f"
  done
done < outputs/tformer/shift/chosen_specs.txt
uv run python scripts/tformer_results.py > /dev/null 2>&1 || echo "[$(date +%T)] FAILED results"
echo "[$(date +%T)] shift done"
