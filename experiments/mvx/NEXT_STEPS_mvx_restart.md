# mvx — resume after the 2026-11-30 ~22:15 system restart

Queue scripts copied from the session scratchpad to `experiments/mvx/queue_scripts/` (the scratchpad lives in /tmp).
Latent cache (12 GB) survives in `outputs/mvx/latent_cache/` → stage A reruns in minutes.

## Killed by the restart — rerun (all stride-8 ssp126, combo2 base = qse + pqsnk90i + mc3 + oyd05 + txd + ptl, `--latent-cache`)
1. `_tcpln_ty2` n100 — the main test of the corrected year-to-year tilt. Log diag_combo2_tcpln_ty2_s8.log.
2. `_tcpln_tyx2` n100 — tilt on tasmax only. Log diag_combo2_tcpln_tyx2_s8.log.
3. hyb v3 `_tcpln_clt_cla` — cloud anomalies only. Log diag_hyb3_cla_tcpln_s8.log.
4. Tail Optuna paired seed check (combo2 setting vs trial 34, seeds 100–104) — if gain > 2 se, held-out run of trial 34 on the _tcpln base.
5. After #1: `_tcpln_ty2` n200 (queue_n200.sh) — tests whether _ty's CSDI/SU tracking loss is realization-mean noise.

## Finished but not yet reported/journaled
- om05 (monthly transitions, oyd 0.5) — exit 0, score to read from its log.
- recon `_tcpln_ty2` on ssp370 — exit 0, read seasonal/annual variance, spells, TNn/TXx sd vs truth.

## Standing
Best subset sim `_tcpln` 0.0209; full-fold combo2 0.0231 vs best 0.0439. No submission pending (submitted gmtsm21, LB 0.09874).
Load rule: 5-min load < 26; memory-capped scopes; launches detached via setsid, stop by PID (never via the tool's task stop).

## Update 01:50 (2026-12-01)
- mvx SSP2-4.5 submission BUILT + verified 01:41 (outputs/mvx/submit/mvx_reg_..._n50_cal364_s0/submission_*.parquet). NOT uploaded; user decides.
- Done: _tcpln+_tyx2 0.0208; _ty2 recon variance read (interannual sd ratio 0.70 -> 0.95).
- Running: tcpln_ty2 n200, hyb3, tail paired seed check (outputs/mvx/logs/tail_paired.log).

## Update 05:10 (2026-12-01)
- Adopted so far (equal-R subset gains): _tcpln; tasmax gated tilt with shrink (_tyx2_tygs1p88, +0.0013); rain tail t34s093 (+0.0004); antithetic (+0.0007 at n100); R ≥ 200 (score ≈ 0.0250 − 0.44/R).
- Running: combo4 n200 (= _tcpln + tygs + t34s093; logs diag_combo3_n200_s8), combo4 + _anti n200, hyb v4 (_clw0p3).
- Open: TNn NH cold bias −0.75 K (2015–2074) → qse tasmin lower-tail forced delta (see journal 05:08). hyb v4 result. Then: full-fold SSP1-2.6 of the best combination at n200+, and a rebuilt submission only if the user wants an mvx file.
