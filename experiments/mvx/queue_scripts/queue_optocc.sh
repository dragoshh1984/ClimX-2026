#!/bin/bash
cd /home/babi/projects/ClimX-2026
until grep -q "^exit" outputs/mvx/logs/diag_hyb_qse_mc2_txd_cy4_s8.log; do sleep 30; done
echo "[$(date +%T)] launch occ optuna"
OMP_NUM_THREADS=2 systemd-run --user --scope --unit=climx-mvx-optocc -p MemoryMax=30G nice -n 10 uv run python outputs/mvx/code_snap/optuna_20261130_182549/scripts/mvx_optuna.py run --block occ --n-trials 60 --workers 5 > outputs/mvx/optuna/occ_run.log 2>&1
echo "exit $?" >> outputs/mvx/optuna/occ_run.log
echo done
