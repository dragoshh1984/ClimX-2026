#!/usr/bin/env bash
# v6 + rain memory + `_bc1` (offsets collected under the v6 settings), seed 0. Waits for the SSP5-8.5 v6 collect.
# Pairs: v6 + memory s0 0.0249 (exact temps up to GPU nondeterminism), v6 CRN s0 0.0242.
set -euo pipefail
cd /home/babi/projects/ClimX-2026
D1=outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_crn_fm128e30h8ncrt_n50_cal364_s0/ssp126_on_ssp370_stride8
D2=outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_crn_fm128e30h8ncrt_n50_cal364_s0/ssp126_on_ssp585_stride8
while systemctl --user list-units --plain --no-legend 'climx-mvx-bccolv6*' | grep -q scope; do sleep 60; done
for d in "$D1" "$D2"; do n=$(ls "$d"/bc_c*.npz 2>/dev/null | wc -l); [ "$n" -eq 7 ] || { echo "collect incomplete in $d ($n/7)"; exit 1; }; done
T=$(date +%H%M)
exec systemd-run --user --scope --unit=climx-mvx-v6lmbc1-s0-$T -p MemoryHigh=35G -p MemoryMax=45G env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 scripts/mvx_snap.sh v6lmbc1s0 eval --fold ssp126 --cell-stride 8 --workers 5 --seed 0 --marg qse --marg-pr qsnk90i --qsn-k 90 --qsnk-h 1.09 --occ mc3 --occ-year-dry --ptl --ptl-p0 0.984 --ptl-scale 0.93 --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only --ty-gate 1.88 --ty-gate-scale --antithetic --n-real 100 --crn --flow --flow-no-cond --flow-rank --flow-temps-only --memflow 30 --memflow-int --memflow-no-xc --memflow-rain-only --memflow-cell --memflow-lead --memflow-mm --memflow-steps 6000 --bc "$D1,$D2" --bc-w 1.0
