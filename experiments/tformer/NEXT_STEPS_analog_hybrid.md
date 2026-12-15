# NEXT_STEPS — analog field-level hybrid (paused 2026-12-05 17:20, user: "take a break, stop everything")

## State
- Best 3-fold: field-level hybrid, temperature fields from the submitted arm, pr field from analog v2 `_gtb21`:
  0.0462 / 0.1806 / 0.2190 = 0.14860 vs submitted 0.14805 (+0.00054, positive on every fold). Journal 15:40.
- SSP2-4.5 analog render (scripts/analog_submit.py) stopped with bands 00–08 done in
  outputs/tformer/submit/analog_lap1.5_n160_ms_gtb21_cal364_s0/ (resumes: existing bands are skipped).
- Optuna search (scripts/analog_optuna.py) built, not started; scorer validation run stopped before it printed.

## Resume, in order
1. Finish the hybrid file (~2.5 h, bands 09–15) and assemble:
   T=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-gfs-fpr-aerb-ghgsep-ods-ccn-easo2-hfc-so2c-twg-ombc-ch4_gmtsm21_ampscm_cal364_s0
   systemd-run --user --scope --unit=climx-anasub-ssp245 -p MemoryHigh=60G -p MemoryMax=72G \
     uv run python scripts/analog_submit.py --gmt twobox-sm21 --workers 14 --hybrid-temp "$T"
   Then verify the hybrid parquet (rows 4,755,456, row order, finite, Kelvin, pr land means vs the submitted file
   within a few %) and hand to the user (never upload). Rule-4 note: field-level combo; user may confirm on forum.
2. Validate the search scorer: scratchpad val_optuna.py logic = AO.FoldData('ssp126', parity=None) + AO.evaluate on
   defaults must reproduce outputs/tformer/runs/analog_lap1.5_n160_ms_gtb21_cal364_s0/ssp126/score_ssp126.json pr
   per-index values; note seconds per fold.
3. Run the search: uv run python scripts/analog_optuna.py run --n-trials 30 --workers 14 (memory-capped scope);
   then `best`; confirm top 1–3 with run_analog.py eval on all cells and all 3 folds (585 never searched).
4. Paused screens to requeue: analog `--t-shrink 1.0` ssp126 (standalone only); `--q-strength 1.0` (`_qs1`,
   hybrid 126 0.04626) on ssp370/ssp585.

## Paused 2026-12-05 22:52 (system updates)
- SSP2-4.5 analog render: bands 00–14 done; band 15 (small, ~10 min) remains. Resume with the same command
  (`analog_submit.py --gmt twobox-sm21 --workers 14 --hybrid-temp "$T"` in scope climx-anasub-ssp245); it skips
  finished bands, then assembles analog + the hybrid parquet.
- Scorer validated (exact match to official ssp126 pr per-index). Optuna search `climx-anaopt`: trials 0–8 done
  (best trial 3: −0.00902 vs trial-0 baseline −0.01010, +0.00108 search objective ≈ +0.0004 hybrid). Trial 9 was
  interrupted and stays RUNNING in study.db (ignored by TPE). Resume: `analog_optuna.py run --n-trials 21 --workers 12`
  (n-trials counts NEW trials; study reloads from sqlite).

## DONE 02:12 12-07, LB 0.10183 — SUBMIT (user order 2026-12-06 20:30: "remember urself to submit it at 2")
At the first status-loop tick after 02:05 local on 2026-12-07, submit
outputs/tformer/submit/hybrid_P-analog_lap1.5_n160_ms_same0.1-4_gtb21_cal364_s0/*.parquet
(`uv run kaggle competitions submit -c climx-main-track -f <file> -m "..."`), then check `kaggle competitions submissions`
and journal the LB score. The 20:24 attempt got 400 (daily quota used at 09:33).

## 2026-12-08 10:10 — search extended
- The note above was stale: trials 0–30 finished on 2026-12-06 01:16, best trial 13 (−0.00889 vs −0.01010).
- Extended with 21 more trials (`climx-anaopt`, 10 workers, cap 72G). Any new best gets confirmed on all cells x 3 folds
  with run_analog.py eval before it touches the hybrid.
