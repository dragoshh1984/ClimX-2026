# Extra time axes: shared timing and within-run memory (2026-12-12)

Owner: idxfit lane. Analysis scripts are throwaway (scratchpad `probes/taxes*.py`, `memtruth.py`, `memceil.py`); numbers below are
the record. Nothing here is a submission path; index-level additions are oracles only.

## Why only two kinds of time structure can move the score

- The score is nNSE of the realization-mean index per calendar year. Random variation that differs between realizations
  averages out, and the truth's own weather luck cannot be predicted.
- **Shared timing:** something common to every scenario run in the same calendar year. Candidates are the 11-y solar cycle
  (identical across CMIP6 SSPs and absent from our forcing files) and memory of the shared 2014 start state.
- **Within-run memory:** season-to-season persistence inside one realization. This cannot be timed to the truth.
  It can still move the realization mean through NONLINEAR indices (GSL, TXx / TNn, WSDI / CSDI, Rx5day, CDD / CWD, SDII),
  whose expected value depends on how the seasons of one year co-vary.

## 1. Shared timing (side item): not detected

Gate #0 setup:
- For each held-out fold A, the per-year residual is r_A = truth_A − v13 pred_A (729, s0).
- The common mode c_A is the mean anomaly of the two training SSPs in the same calendar year, under two definitions:
  - V1: x − 21-y running mean;
  - V2: x − a per-run cubic in Ghat.
- r_A and c_A are averaged per AR6 region; we report the mean correlation across regions, with a 300× year-shuffle null.

Results:
- **Indices:** after 2017 no fold shows a positive correlation.
  - 2018–2100: temp indices +0.010 / −0.050 / −0.005 (ssp126 / 370 / 585, V1), z +0.5 / −2.4 / −0.2.
  - 2018–2100: pr indices −0.014 / −0.068 / −0.045.
  - The only bins with z ≥ 2 are 2018–30 on ssp126 temp (+0.090, z +2.1), and the negative ones on ssp370.
- **Fields:** the same holds for annual tas / pr anomalies.
  - Pairwise global-land correlations between the runs, 2018–2100: tas −0.11 / +0.07 / +0.04; pr −0.13 / −0.01 / −0.15.
  - The sd of r under no relation is ≈ 0.11, so these are consistent with zero.
- **Solar band** (cosine periodogram 8–14 y, global land, V1 anomalies):
  - SSP common mode, 2018–2100: no peak above the shuffled 95% max (peak P=14, 0.052 K vs 0.061). At P=11 the amplitude is
    0.006 K. Individual runs at P=11: 0.052 / 0.036 / 0.006 K with inconsistent phases (−1.51 / +1.60 / −2.54 rad).
  - hist 1850–2014: peak P=14, 0.110 K, above its null of 0.085 (probably volcanic, which the SSPs do not prescribe in the
    future). At P=11 the amplitude is 0.039 K, phase −1.48 rad (1950–2014) vs SSP common mode −1.16.
  - pr: no peak above null in the SSPs.
- **Oracle ceiling** (analysis only): v13 + γ·c, with γ per index × region fitted on the HELD-OUT residual for 2018–2100.
  - Free γ: −0.00030 / −0.00042 / +0.00000.
  - γ ≥ 0: −0.00023 / +0.00004 / +0.00011.
  - The ceiling is ≈ 0, below the 0.0001 / fold gate.

Reading: no shared timing beyond the 2015–17 anchor v13 already uses. A solar signal in the SSPs, if present, is at most a few
hundredths of a K globally. The manual 11-y arm is not worth GPU time unless the user insists (it would be built from the
hist fit: 0.039 K amplitude, phase −1.48).

## 2. Truth memory, forcing-aware (for the seqgen lane too)

Method:
- Monthly tas / tasmax / tasmin / pr on the 6963 stride-4 land cells; hist 1850–2014 and the 3 SSPs.
- Anomaly A = minus a per-cell, per-month FORCED fit: ridge on [1 + the 13 v13 forcing features: Ghat, Ghat², Ghat_slow,
  lnCO2, global SO2 / BC / OM, 6 local aerosol tokens], pooled over the 4 runs.
- Anomaly B = A minus its own 21-y running mean per run. This removes the slow residual: decadal internal variability, plus
  forced misfit the features cannot express.
- Seasons: DJF (December of the previous year), MAM, JJA, SON. AR6-regional cos-lat means.
- Statistic: correlation, averaged over the 46 regions. Null: year shuffles within each run (300×).
- Forcing dependence, per region: y = (a + b·(G − Ḡ))·x on run-standardized series, G = smoothed true GMT of the lead year.

### Lag 1 season (mean regional r; null sd ≈ 0.01–0.02)

| pair | tas A | tas B | tasmax B | tasmin B | pr B |
|---|---|---|---|---|---|
| DJF→MAM | +0.74 | +0.57 | | | +0.18 |
| MAM→JJA | +0.77 | +0.56 | | | +0.12 |
| JJA→SON | +0.78 | +0.56 | | | +0.17 |
| SON→next DJF | +0.71 | +0.50 | | | +0.13 |

- tasmax and tasmin track tas to within ±0.02 in A. B for tasmax / tasmin was not printed separately.

Lag 1 year, same season:
- tas A: +0.58 / +0.62 / +0.73 / +0.68 (DJF / MAM / JJA / SON).
- tas B: +0.25 / +0.26 / +0.34 / +0.32.
- pr B: −0.01 / −0.03 / +0.01 / +0.03, i.e. none.

Per run, B, lag 1 year (hist / ssp126 / ssp370 / ssp585):
- JJA: +0.43 / +0.19 / +0.17 / +0.32.
- DJF: +0.34 / +0.13 / +0.11 / +0.20.
- hist is the highest, probably because volcanic responses are not in the forcing features and stay in its anomalies.

Per GMT bin, B, lag 1 year JJA (<1 / 1–2 / 2–3 / >3 K): +0.43 / +0.24 / +0.09 / +0.21. The <1 K bin is mostly hist, so
binning confounds GMT with run. Slope b per K: −0.09 on average, with |t| > 2 in 43–59% of regions. Within the SSPs alone
there is no monotonic forcing trend: ssp585 holds more year-to-year memory than ssp370.

Per local-SO2 tercile, B, lag 1 season: 0.40–0.51. No consistent ordering.

Precipitation: seasonal lag +0.12–0.18 in both A and B. No year-to-year memory.

Reading:
- Seasonal temperature memory is strong: r ≈ 0.5–0.6 after removing the forced fit AND the 21-y residual.
- Year-to-year memory in the SSPs is modest: r ≈ 0.1–0.3.
- Neither has a robust forcing dependence inside the SSPs. The apparent weakening with GMT comes from hist vs SSP.

### What the generators keep (structural)

idxfit:
- Each target year is ONE real donor year, warped. Within-year season-to-season memory is the truth's own, apart from the
  warp's monthly mean / scale map.
- Cross-year memory (lag 1 year, and Dec → Jan of the next calendar year) is absent.
- That cannot change the realization mean of any calendar-year index. Every index here is computed within Jan–Dec, GSL
  included. The exception is the first 4 days of Rx5day (5-day sums across the year boundary).

seqgen blk3sd:
- It switches donor every 3 months, so the r ≈ 0.5–0.6 seasonal memory is broken at every block edge.
- That biases the nonlinear indices of the realization mean: GSL (onset and offset in different blocks), TXx / TNn and
  Rx5day (max over blocks), WSDI / CSDI / CDD / CWD (runs crossing block edges), SDII.
- Additive counts keep their expectation: FD / SU / ID / TR / R10mm / R95p.
- §3 sizes this.

## 3. Ceiling: what losing cross-season memory costs (season-shuffle test, per SSP)

Setup (analysis only; truth daily fields of each SSP; `probes/memceil2.py`, N=16 draws per year, ±5 y forcing-matched windows):
- **intact:** E over the window of each real year's own indices, computed exactly. This is the whole-year-donor case (idxfit).
- **broken:** each quarter (JFM / AMJ / JAS / OND) comes from an independent window year. This is the 3-month-block case
  (blk3sd-like).
- **ctrl:** whole random window years, drawn like broken. It is the noise and edge control, and it also absorbs an artifact
  of the 364-day year 2100 in saturated GSL / TR cells.
- **Score:** nNSE(E_intact + lp21(E_m − E_intact)) − nNSE(E_intact) against the same SSP's truth.
- **net = broken − ctrl** is the memory effect.

| net (broken − ctrl) | ssp126 | ssp370 | ssp585 |
|---|---|---|---|
| **15-index mean** | **−0.00073** | **−0.00095** | **−0.00080** |
| TXx | −0.0052 | −0.0061 | −0.0039 |
| TNn | −0.0025 | −0.0031 | −0.0036 |
| CDD | −0.0023 | −0.0023 | −0.0024 |
| CWD | −0.0020 | −0.0021 | −0.0020 |
| Rx5day | −0.0013 | −0.0015 | −0.0015 |
| SDII | −0.0002 | −0.0003 | −0.0004 |
| WSDI | +0.0004 | −0.0003 | +0.0006 |
| FD / ID / SU / TR / GSL / CSDI / R95p / R10mm | within ±0.0007 (additive counts: expectation unchanged up to noise) | | |

Mechanism: with independent quarters, the expected annual maximum rises and the minimum falls, because the seasons no
longer co-vary. Breaking memory shifts TXx by +0.019 sd and TNn by −0.007 to −0.020 sd on average; ctrl shifts ≈ 0.
The longest dry / wet spells and the 5-day maxima move the same way.

Forcing dependence: the cost is the same at low and high forcing (−0.0007 to −0.0010; not monotone in GMT).

Reading:
- A generator with 3-month donor blocks (seqgen blk3sd) loses ≈ 0.0007–0.0010 per fold through TXx / TNn / CDD / CWD /
  Rx5day. Fully restoring cross-season memory is worth up to that much. This is well above the 0.0001 gate, so it is the
  Phase 2 target for the seqgen lane: donor conditioned on the previous block's anomaly.
- Use the §2 coefficients: tas lag 1 season r ≈ 0.50–0.57 after the forced fit and the 21-y high-pass, pr ≈ 0.12–0.18.
- Make the coefficient forcing-dependent, as the user asked. Inside the SSPs the dependence is weak and not monotone, so
  fit it per region on GMT and expect a small slope.
- idxfit (whole-year donors) already keeps this memory: its gain is ≈ 0 by construction. Its only missing memory
  (cross-year) cannot move calendar-year indices. No idxfit Phase 2 build is warranted on this evidence.
