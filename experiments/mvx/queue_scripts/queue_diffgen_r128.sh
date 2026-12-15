#!/usr/bin/env bash
# After v5's eval: the better of v4/v5 (by R->inf on ssp126) gets an R=128 eval (no extrapolation). Log: diffgen.log
cd /home/babi/projects/ClimX-2026
L=outputs/tformer/logs/diffgen.log
while systemctl --user list-units --plain --no-legend 'climx-*' | grep -q .; do sleep 60; done
E=$(uv run python -c "
import json
s={e: json.load(open(f'outputs/tformer/runs/diffgen_u64_do0.2_e{e}_k25_n32_qdmshift_cal364_s0/ssp126/score_ssp126.json'))['r_inf']['score'] for e in (30,60)}
print(max(s, key=s.get))")
echo "[$(date +%T)] R=128 eval of e$E (ssp126)" >> $L
systemctl --user list-units --plain --no-legend 'climx-*' | grep -q . && { echo "[$(date +%T)] busy, abort r128" >> $L; exit 1; }
systemd-run --user --scope --unit=climx-diffgen-r128-ssp126 -p MemoryHigh=90G -p MemoryMax=100G \
  uv run python scripts/run_diffgen.py eval --fold ssp126 --dropout 0.2 --epochs $E --n-real 128 --cell-chunk 64 --workers 14 \
  > outputs/tformer/logs/diffgen_r128_ssp126.log 2>&1 || { echo "[$(date +%T)] FAILED r128" >> $L; exit 1; }
echo "[$(date +%T)] $(grep -h 'qdmshift_cal364_s0 \|R->inf' outputs/tformer/logs/diffgen_r128_ssp126.log | tr '\n' ' ')" >> $L
