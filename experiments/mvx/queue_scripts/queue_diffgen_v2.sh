#!/usr/bin/env bash
cd /home/babi/projects/ClimX-2026
L=outputs/tformer/logs/diffgen.log
echo "[$(date +%T)] v2 eval ssp126 k50" >> $L
systemd-run --user --scope --unit=climx-diffgen-eval2-ssp126 -p MemoryHigh=70G -p MemoryMax=80G \
  uv run python scripts/run_diffgen.py eval --fold ssp126 --steps 50 --workers 12 > outputs/tformer/logs/diffgen_eval2_ssp126.log 2>&1 || { echo "[$(date +%T)] FAILED v2" >> $L; exit 1; }
echo "[$(date +%T)] $(grep -h 'qdmshift_cal364_s0 \|R->inf' outputs/tformer/logs/diffgen_eval2_ssp126.log | tr '\n' ' ')" >> $L
