#!/usr/bin/env bash
# `_bc` step 2: wait for both collect runs (SSP3-7.0, SSP5-8.5 recon with the fold-ssp126 model), then run the held-out
# SSP1-2.6 apply arm `_rket_crn_bc0p5` (exact pair with `_rket_crn` s0 = 0.0234). Memory-capped scope, nice 10.
set -euo pipefail
cd /home/babi/projects/ClimX-2026
D1=outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_rket_crn_n50_cal364_s0/ssp126_on_ssp370_stride8
D2=outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_rket_crn_n50_cal364_s0/ssp126_on_ssp585_stride8
while systemctl --user list-units --plain --no-legend 'climx-mvx-bccol*' | grep -q scope; do sleep 60; done
for d in "$D1" "$D2"; do n=$(ls "$d"/bc_c*.npz 2>/dev/null | wc -l); [ "$n" -eq 7 ] || { echo "collect incomplete in $d ($n/7)"; exit 1; }; done
T=$(date +%H%M)
exec systemd-run --user --scope --unit=climx-mvx-rketcrnbc-s0-$T -p MemoryHigh=35G -p MemoryMax=45G env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 scripts/mvx_snap.sh rketcrnbc05s0 eval --fold ssp126 --cell-stride 8 --workers 5 --seed 0 --marg qse --marg-pr qsnk90i --qsn-k 90 --qsnk-h 1.09 --occ mc3 --occ-year-dry --ptl --ptl-p0 0.984 --ptl-scale 0.93 --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only --ty-gate 1.88 --ty-gate-scale --antithetic --n-real 100 --rank-eps temps --crn --bc "$D1,$D2" --bc-w 0.5
