# Transformer solutions with map-location queries

Eight solutions = 2 families × 4 map-query variants, each evaluated on full-resolution LOSO
(stride-4 grid, land cells, official AR6 mask) next to the current best, `pangolin`.
Results: `LEADERBOARD.md` (this folder) and the viewer `outputs/tformer/index.html`.

## Run names

`<base>_<what differs>_<value>_s<seed>`:

| part | meaning |
|---|---|
| `pangolin_qdm_<q>` | `pangolin`'s donor draws (GMT kernel h = 0.6 K, fitted shared-start anchor, 243 realizations); its mean-only pattern shift is replaced by quantile delta mapping (`qdm`) driven by the transformer |
| `argen_<q>` | no donors: an **a**uto**r**egressive daily **gen**erator conditioned by the transformer; 81 realizations |
| `argen_<q>[_inz<σ>][_ss<p>[x<k>]][_hid<H>][_skip][_doyh<K>][_ep<E>]` | argen v2 rollout-stability knobs (2026-12-07, Lehmann et al. 2026): input noise sd σ in z-space (`--gen-noise`), scheduled sampling with prob p over k passes (`--gen-ss`, `--gen-ss-passes`), GRU width H (`--gen-hidden`), previous-day→head skip (`--gen-skip`), K day-of-year harmonics (`--gen-doyh`), E max epochs (`--gen-epochs`); defaults omitted from the name |
| `<q>` = `region` | one learned query per AR6 region, refined by attention to the forcings; cell = region state + position offset |
| `<q>` = `anchor` | 64 learnable anchor points (lat, lon, width, content), initialized at the 46 AR6 centroids + 18 on a Fibonacci sphere; cell = distance-kernel mix of anchor states |
| `<q>` = `cell` | every cell its own query: Fourier(lat, lon) + AR6 embedding + statics |
| `<q>` = `hier` | global token → region tokens → cells; cells attend to forcings and region tokens |
| `s<seed>` | torch / numpy / draw seed |

## What is modelled

- **Inputs (all distinct signals).** 30 global tokens per year: Ĝ (fold GMT emulator), F_ghg, lnCO₂, CH₄,
  N₂O, CFC-11-eq, CFC-12, global SO₂, BC, OM, each raw + 4-y + 100-y exponential memory. Plus 6 local
  per-cell features: log-scaled local SO₂, BC, OM emissions, raw + 4-y memory. SO₄_PR (= 0.026·SO₂) and
  BC_N (≈ 9·BC_AX) are exact duplicates and are folded in. Full-resolution forcing maps:
  `scripts/full_forcing_convert.py`.
- **Map priors** use only the organizers' AR6 mask (`src/climx/ar6_full_mask.json`, from `rnNSE.py`),
  grid lat/lon, and per-cell statics computed from the 1850–1900 historical run. No external data.
- **qdm family output:** per (year, cell) monthly quantiles of tas, tasmax, tasmin (levels 2–98 %) and
  log1p(pr) (levels 30–99 %). Each donor day is moved by Q̂(target forcing) − Q̂(donor forcing) at its
  rank (`src/climx/qdm.py`), so the model's own bias cancels. Day sequences stay the donor's.
- **gen family output:** a GRU over the 365 days of each (year, cell), conditioned by the transformer,
  emitting standardized tas, log(tasmax − tas), log(tas − tasmin), a dry / drizzle (0.1–1 mm) / wet (≥ 1 mm)
  category and the amounts. Trained by exact likelihood. Sampled ancestrally.

Both families output daily fields; indices are computed per realization by the index code, then the
unweighted mean over realizations of the one emulator (rules 1–4 in `CLAUDE.md`).

## Evaluation protocol

- LOSO folds ssp370, ssp126, ssp585. Historical is always in training. The held-out SSP is used only for
  scoring, plus a train-vs-held-out loss diagnostic at evaluation time.
- **Epoch selection without the held-out SSP:** inner A fits hist + train[0] and validates every epoch on
  train[1]; inner B swaps them. E* = round(mean best epoch). The final model is fitted on hist + both
  training SSPs for E* epochs. Epoch 0 (untrained) is logged: for qdm it is exactly "historical-mean
  quantiles", the trivial baseline the curve must beat.
  - Known approximation: the GMT emulator and the normalizers are fitted on both training SSPs, so in
    inner A/B they have seen the inner validation scenario. This affects epoch selection only.
  - Inner tasks train on one SSP, so one of them is always an extrapolation (e.g. ssp126 → ssp585). This
    biases E* low. That is the honest price of not touching the held-out scenario.
- Score: full-res region nNSE on the stride-4 land cells (`scripts/full_loso.py` scoring, frozen hard
  cohort `experiments/roggi/hard_cells_full_stride4.json`). Ocean cells are unscored; they are filled
  from `pangolin`'s fold prediction so the arrays are complete.
- Proxy offset (memory, measured on two submissions): LB ≈ mean(ssp126, ssp370) − 0.010; deltas carry
  over about 1:1.

## Files

| file | role |
|---|---|
| `scripts/full_forcing_convert.py` | full-res forcings → `data/full_cache/forcing_<key>.npz` |
| `scripts/tformer_prep.py` | land-cell daily fields, monthly quantiles, local forcings, statics → `outputs/tformer/cache` |
| `src/climx/tformer_data.py` | tokens, normalizers, region-equal weights, generator transforms |
| `src/climx/tformer.py` | backbone, the four query variants, quantile head, generator |
| `src/climx/qdm.py` | quantile delta mapping of donor days |
| `scripts/run_tformer.py` | `train` / `eval` one (family, variant, fold); `--smoke` for plumbing |
| `scripts/tformer_queue.sh` | the queue (two lanes, resumable) |
| `scripts/tformer_results.py` | leaderboard + viewer |

### Added arms (2026-11-24)

| part | meaning |
|---|---|
| `pangolin_qdm_<q>_resid` | as `pangolin_qdm_<q>`, but the network predicts the residual of a linear quantile pattern Q ≈ A + B·Ĝ fitted per (month, var, level, cell) on the fold's training rows; inner selection may pick 0 epochs (pure linear quantile pattern scaling) |
| `pangolin_qdm_shift_<spec>` | no network: pangolin's donors + QDM with a per-cell ridge forced-response model of the quantiles, Q ≈ A + Σ B_j·x_j (`src/climx/shift.py`); Ĝ unpenalized, the added predictors shrunk with λ chosen on the inner tasks. `<spec>` = predictor codes joined by `-`: `g` Ĝ, `g2` Ĝ², `gslow` 100-yr memory of Ĝ, `co2` log CO₂, `gaer` global SO₂/BC/OM, `aer` the cell's local SO₂/BC/OM (raw + 4-yr memory). `shift_g` ≡ the linear pattern |
| `…_doy` / `…_wet` / `…_histbase` (suffixes on a `pangolin_qdm_shift_<spec>` run) | renderer / draw options (`run_tformer.py --render doy,wet --draws histbase`): `doy` quantile change piecewise-linear in day of year between month centres instead of a monthly step; `wet` explicit wet-day fraction (ridge on the same predictors, λ on inner tasks) imposed after the intensity mapping (lightest wet days dried / wettest dry days wetted); `histbase` donors uniform over 1961–2014 historical years (forum 748292 recipe) |
| `…_cal364` | fields rendered on the data's calendar: 2100 has 364 days (31 Dec missing in every ClimX file and in the SSP2-4.5 inputs). Before 2026-11-25 every run padded 2100 to 365 days, costing ≈ 0.049 per fold; scores with and without `_cal364` are not comparable |
| `…_gmt3box<f>-<m>-<s>` (suffix) | GMT emulator with three exponential boxes (fast, mid, slow timescales in years) instead of pangolin's two (2, 1000); `run_tformer.py --gmt-taus 2,20,1000`; changes Ĝ everywhere (shift predictors, donor kernel) |
| `wgen_ar3_markov[_rl][_sb][_tc][_tb][_st][_av][_qdmshift|_qdmshiftT|_qdmshiftW|_qdmshiftC][_rlf<f>][_sg][_bk<h>][_dz|_dzm][_wm<N>][_jc<c>][_n<R>]_cal364_s<seed>` | parametric weather generator (`run_wgen.py`); `_rl` = run-length precipitation-occurrence chain (`--occ runlength`); `_sb` = spell-bank wet amounts, each simulated wet spell copies a real training spell's normal-score sequence of the same length (`--amt bank`); `_tc` = correlated tas/tasmax/tasmin random streams (`--tcorr`); `_tb` = temperature year bank, each simulated year copies a real training year's joint standardized anomalies (`--temp-bank`, replaces the AR(3) part despite the `ar3` base name); `_st` = bank years without replacement across a target year's realizations (`--strat`); `_av` = antithetic precipitation pairs (`--anti`); `_qdmshift` = its expected monthly quantiles mapped onto the qshift forced quantiles (`--qdm-target <spec>`); `_qdmshiftT` = the same on temperatures only, precipitation stays the generator's (`--qdm-temps-only`); `_qdmshiftW` = temperatures plus wet-day pr amounts only, occurrence kept (`--qdm-pr-wet`); `_qdmshiftC` = temperatures plus wet-day intensities mapped at equal wet-day rank, occurrence kept (`--qdm-pr-cond`); `_n<R>` = R realizations when not the default 120; `_rlf<f>` = run-length occurrence probabilities clipped to [f, 1 − f] instead of [0.005, 0.995] (`--rl-floor`, v13); `_sg` = wet-day log-amount spread linear in Ĝ (`--pr-sdg`, v14); `_bk<h>` = temperature bank years drawn with probability ∝ exp(−ΔĜ²/2h²) around the target year, with replacement (`--bank-kernel`, v15); `_bk<h>s` = the same drawn systematically (`--bank-systematic`, v22); `_dz` = dry days (< 1 mm) drawn from the training dry-day amount quantiles instead of the cell-month mean (`--drizzle-draw`, v16); `_dzm` = `_dz` with the QDM generator quantiles computed under the mean drizzle (`--qstat-drizzle-mean`, v17); `_wm<N>` = with `_qdmshiftW`, also leave the first N pr levels above a dry level unshifted (`--wet-margin`, v18); `_jc<c>` = lognormal mean correction (s_t² − s_g²)/2 added to the pr target quantiles, clipped ±c (`--pr-jensen`, v20); `_jc<c>m<v>` = the same with lower clip v instead of −c (`--pr-jensen-min`, v21) |
| `diffgen_u<w>[_do<p>]_e<E>_k<K>[_eta<η>]_n<R>_qdmshift_cal364_s<seed>` | guide rank 6, conditional diffusion weather generator (`src/climx/diffgen.py`, `scripts/run_diffgen.py`): one sample = one land cell's whole year (365 days × tas, log-DTR up, log-DTR down, log1p pr), 1-D U-Net (width `w`, 2-day patch stem, FiLM conditioning on the shift model's forced monthly quantiles + statics + Ĝ), v-prediction cosine schedule, `_do<p>` = ResBlock dropout p; trained `E` epochs × 2000 steps × 1024 cell-years, best held-out-val EMA checkpoint; eval = DDIM with `K` steps (`_eta<η>` = stochastic DDIM when η ≠ 0), `R` realizations per (cell, year), QDM from the samples' mean monthly quantiles onto the qshift forced quantiles. score json also holds `r_inf` = 2·S_R − mean(S_halves) (finite-R correction, screening estimate). Checkpoints: `outputs/tformer/diffgen/diffgen_u<w>_e<E>_s<seed>/<fold>/` (ckpt.pt, curves.jsonl, report.html) |
| `distemu_q<L>_w<d>_<pred>_hist<y0>_…` | `scripts/run_distemu.py`: per-day distributional emulator, L quantile levels, ±d-day windows, predictors, source years y0–2014 rank-mapped (value replacement); name codes at the top of the script |
| `analog_lap<k>_n<R>_ms_…` | `scripts/run_analog.py`: native arsen-v7 structure — Laplace donor kernel k K, R members, monthly mean + log-std scaling (`ms`); name codes at the top of the script |
| `…_lv15…` | env `CLIMX_QLEVELS=lv15`: 15 monthly quantile levels for the forced-distribution model (temps 0.005–0.995, pr 0.20–0.999) instead of 7 |
| `…_ctr<c>…` | `run_tformer.py --center c`: subtract share c of the drawn donors' mean anomaly vs their forced quantiles |
| `…_shr<sT>-<sPR>…` | `run_tformer.py --shrink sT sPR`: apply only that share of the donor→target quantile change |
| `…_prh<h>…` | `run_tformer.py --pr-kernel-h h`: precipitation from its own donor draws with kernel h K (temperature keeps 0.6 K) |
| `…_h<h>…` | `run_tformer.py --kernel-h h`: GMT donor-kernel width in K (default 0.6) |
| `…_n<R>…` | `run_tformer.py --n-real R`: donor realizations (default 243) |
| `…_ic<p>…` | `run_tformer.py --ic-share p`: for target years 2015–2019, a share p of each year's donor draws is replaced by a training SSP's same calendar year (shared end-2014 branch state) |
| shift code `rg` (`…-rg_…`) | emulated AR6-regional temperature as an extra shift predictor (`run_tformer.regional_ghat`): per-region two-box emulator on the Ĝ design, fitted on training rows, predicted from forcing |
| shift codes (2026-12-02, forcing + chemistry research) | `gfs` Ĝ's fast and slow box parts as two columns (`emulate.gmt_parts`); `fpr` unfiltered F_ghg + log1p(global BC / hist mean) (fast precipitation term); `aerreg` log1p(regional mean / hist mean) of full-grid SO₂ and BC over E+S Asia, Europe+N America, rest (6 cols); `aerb` / `aerb500` / `aerb1500` transported SO₂ burden = area-weighted Gaussian blur (σ 1000 / 500 / 1500 km) of the full-grid map at the cell, B/b0 and log1p(B/b0); `hemi` (NH−SH)/(NH+SH) SO₂; `ghgsep` ln CO₂, √CH₄, √N₂O as separate columns; `ods` max(EF(CFC12, 3) − its 1980 value, 0); `hfc` CFC11eq − a·EF(CFC12, 3) (a by OLS 1850–1995); `ch4` EF(ln(CH₄/722), 4); `easo2` East-Asia share of global SO₂; `so2c` global mean of s/(1+s/s*); `ccn` ln(1+N/N0), N = 1000-km blur of κ-weighted SO₂+OM at the cell; `twg` global mean of ln(1+N/N0); `ombc` per-cell ln((OM+ε)/(BC+ε)). Formulas in `src/climx/shift.py` docstring; full-grid features cached in `outputs/tformer/shift/aerfeat_n<C>.npz` |
| `…shift_g-g2-gslow-co2-gaer-aer_allfeat_…` | `run_tformer.py --shift-label g-g2-gslow-co2-gaer-aer_allfeat`: the gmtsm21 best spec plus ALL new codes `gfs+fpr+aerreg+aerb+hemi+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4` in one ridge (λ on inner tasks) |
| `…shift_g-g2-gslow-co2-gaer-aer_gatedfeat_…` | as `allfeat` but only the codes that passed the 2026-12-02 gate (list in JOURNAL 2026-12-02 and `experiments/tformer/SHIFT_DIAG_feat*.md`) |
| `_qbc<w>` | `--qbc <delta files> --qbc-w w`: per-cell daily-field correction from the fold model's training-SSP recons (mvx `_bc` estimator ported, `scripts/qshift_dump.py --bc-collect`); weight w |
| `_dfapi` | `--dayfix api`: fold-wide monthly slope δ_m added to dry-day tasmax × standardized API (k 0.95), δ fitted on the fold model's training-SSP recons (`scripts/qshift_dayfix_fit.py`, `src/climx/dayfix.py`) |
| `_dfzero` | `--dayfix zero`: fold-wide pooled quantile map near 0 °C (±4 °C window, tapered) for tasmax and tasmin, fitted the same way |
| `_ampdg` | `--amp`: qshift response amplitude κ_v(ΔĜ) (ΔĜ = Ĝ − Ĝ(reference), 5 bins) fitted on training-only tasks (hist 1950–2014 held out from a fit on hist ≤1949 + both training SSPs; the two inner SSP swaps), applied to the target's quantile change since 2014 |
| `_noaerreghemi` (in `--shift-label …_allfeat-noaerreghemi`) | the allfeat spec without the `aerreg` and `hemi` codes: `g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4` (the submitted spec, LB 0.10184 with `_ampscm`) |
| `_ampsc` / `_ampscm` | `--ampsc [--ampsc-anchor mid]`: one global response amplitude κ per temperature variable, from training-only leave-one-SSP-out tasks, interpolated in the target's warming level; `m` = scaled about the target's own 2015–2080 mean (submitted) instead of 2005–14 |
| `_ampscm` + `r` / `r2` | `--ampsc-region interp|mean`: κ per AR6 region (interpolated / task mean) |
| `_ampscm` + `q` / `t` / `mo` / `se` | `--ampsc-level / --ampsc-time / --ampsc-month / --ampsc-season`: κ per quantile level / early-late half / calendar month / local season (months ranked by the cell's own climatology) |
| `_ampscm` + `R` | `--ampsc-index rate`: κ interpolated in the scenario's 2061–2100 Ĝ rate (K/decade) instead of its warming level |
| `_ampscm` + `p` | `--ampsc-pr`: κ also applied to precipitation quantiles |
| `_ampscm` + `x` | `--ampsc-extrap`: linear κ extrapolation outside the task range (default: held flat) |
| `_qs<W><vars>` | `--qsmooth W --qsmooth-vars pr|tn+pr|all`: W-year moving mean of the target's predicted monthly quantiles before rendering |
| `_bag<B>` | `--bag B`: B refits of the shift ridge with Bayesian-bootstrap weights on 10-year blocks; realization r renders from refit r mod B |
| `_ampdgT` | `--amp --amp-vars temp`: `_ampdg` with κ applied to tas/tasmax/tasmin only; precipitation keeps κ = 1 |
| `_dfzero0` | `--dayfix zero0`: `_dfzero` with the map pinned to δ(0) = 0 |
| `_mkv` | `--render mkv`: pr wet/dry occurrence regenerated by a pooled Markov model (p01, p11 per cell × month, linear in Ĝ, all training years), coupled to the rendered chain (src/climx/occgen.py) |
| `_mkvd` | `--render mkvd`: only the forced persistence change b₁₁·(Ĝ_target − Ĝ_donor) on the rendered chain; wet fraction kept |
| `_mkve` | `--render mkve` (v2): per cell × month wet-fraction LEVEL nudged toward the pooled model; rendered year-to-year occurrence kept; wet days added/removed only at wet-spell edges |
| `_mkva` | `--render mkva` (v3): `_mkve` that only adds wet days at spell edges, never removes |
| `…_gmtsm21…` | `run_tformer.py --gmt-target sm21`: the fold's Ĝ emulator is fitted to the 21-year running-mean GMT instead of annual GMT (same 2/1000-year boxes, donor draws unchanged) |
| `…_ogmt-sm21_s0` (outputs/tformer/oracle/) | ANALYSIS ONLY: `run_tformer.py eval --shift … --oracle-gmt` — the held-out key's shift predictors use the true 21-year GMT instead of Ĝ (model fitted as usual): the value of a perfect GMT emulator |
| `…_odonors-near<g>_s0` (outputs/tformer/oracle/) | ANALYSIS ONLY: `run_tformer.py eval --oracle-donors near<g>` — donors are the held-out run's own years g…2g years away from the target year (right climate, no same-year weather) under the same forced quantiles: the ceiling for any day generator |
| `wgen_ar3_markov` | guide rank 5, parametric stochastic weather generator (`src/climx/wgen.py`, `scripts/run_wgen.py`): per cell, temperatures = Ĝ-linear seasonal mean and spread × empirical monthly residual shape, Gaussian copula with yearly AR(1) + 30-day AR(1) + seasonal AR(3) persistence; precipitation = 2-state Markov wet/dry chain (p01, p11 linear in Ĝ) with AR(1)-correlated log-amounts; 120 independent realizations |
| `pangolin_qdm_oracle_<mode>` | **analysis only, never a solution** (`outputs/tformer/oracle/`): QDM with the TRUE held-out quantiles — `raw` each year's own, `smooth21` 21-yr centred mean (true forced response) |
