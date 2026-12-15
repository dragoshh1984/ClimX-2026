# NEXT STEPS — transformer solutions (started 2026-11-23)

## State
- Queue: `nohup bash scripts/tformer_queue.sh > outputs/tformer/logs/queue.log 2>&1 &`
  (resumable: finished trains/evals are skipped). Lanes: qdm and gen in parallel, folds ssp370 → ssp126 → ssp585,
  variants region → anchor → cell → hier.
- Per-step logs: `outputs/tformer/logs/<name>_<fold>_{train,eval}.log`. Results: `experiments/tformer/LEADERBOARD.md`,
  viewer `outputs/tformer/index.html`, per-run `outputs/tformer/runs/<name>/<fold>/report.html`.

## Checks before reading any number as a verdict
1. Epoch-0 val (untrained) vs best val in every `train_meta.json`: the trained model must beat it.
2. `e_star` per fold: very small E* (1–2) means the inner extrapolation task dominated selection.
3. `loss_train_rows` vs `loss_heldout_rows` in each `score_<fold>.json`.
4. Per-index Δ and the most-helped / worst-hurt regions in the viewer.

## Formulations not yet run (ranked)
1. qdm with **residual target**: predict Q − (pangolin pattern-scaled Q) so the network learns only what
   pattern scaling misses. Cheap change in `QData.target`.
2. qdm **inner validation on the historical tail** (1985–2014 held out) instead of single-SSP extrapolation,
   if E* comes out at 1–2 everywhere.
3. gen: sample tasmax/tasmin conditional on the same day's tas (currently independent given the GRU state).
4. Seeds 1, 2 for the best variant of each family (noise floor; lite seed noise was 0.0001–0.0004).
5. Deployment: `full_submit.py` path for the winning variant (all 55 296 cells; queries generalize to unseen
   cells, statics must be computed for all cells). Not built yet. Submit only after the user's go-ahead.

## E* selection picks noise minima (2026-11-24, pangolin_qdm_hier_resid ssp370)
innerA best 0, innerB best 11 with val 0.9687 vs untrained 0.9689 (Δ 0.0002) → E* = round(5.5) = 6 →
held-out 0.1229 vs 0.1273 for E*=0 (same pipeline). Fix: accept an epoch only if it beats the epoch-0 val by a
margin (e.g. > 0.5 % or > 2× the epoch-to-epoch val jitter), and/or take min(E_A, E_B) instead of the mean.

## 2026-11-25 — weather-layer queue (user: "queue everything")
Queued, in order: `scripts/tformer_render.sh` (qshift + doy / wet / doy+wet / doy+wet+histbase, old calendar so they
compare with qshift_s0) → `scripts/tformer_cal.sh` (qshift `_cal364`, the field-level confirmation of the calendar fix)
→ `scripts/tformer_wgen.sh` (`wgen_ar3_markov_cal364`, rank 5). Logs: outputs/tformer/logs/{render,cal,wgen}.log.
- **Rank 6 (conditional diffusion over daily sequences) — NOT built.** Reasons: ~days of work + GPU training at
  192×288 with many realizations; our neural AR generator (`argen_*`, −0.3) suggests the learned-generator family needs
  its exposure-bias problem solved first. Prerequisite evidence that would justify it: wgen (rank 5) or the `wet`/`doy`
  renderers beating QDM-on-donors, i.e. proof that the weather layer — not donors — is where the remaining gain is.
  Design sketch if it is: per-cell-patch 1D temporal diffusion (365-day sequences, 4 vars) conditioned on Ĝ, month
  quantiles from the shift model and the cell's statics; sample whole years (spells intact); indices per sample.
- Submission plan: best arm by LOSO (render queue) + `--cal364`; `tformer_submit.py --render` (band-level wet model) is
  not implemented — needed only if `wet` wins.

