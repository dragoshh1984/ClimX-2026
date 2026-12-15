# Memory-token flow inside mvx — resume doc (2026-12-01)

User idea (16:55): TrajDiT / Epona-style memory tokens for the flow. Evidence and decisions so far are in
experiments/mvx/JOURNAL.md, 15:52 → 17:24. Short version:

- **Gap (measured):** mvx's simulation under-persists extremes against the true SSP1-2.6 data, at q = 0.01 on 218
  cells: tasmin cold DJF 0.237 vs 0.396, heavy rain 0.056–0.058 vs 0.095–0.099. Linear persistence is fine.
  Tools: experiments/mvx/analysis/tail_dep_sim_vs_truth.py and lagcorr_sim_vs_truth.py.
- **Prototype** (`scripts/mem_proto.py`, 4 runs): the memory flow reproduces heavy-rain tail persistence
  (0.118 / 0.126 / 0.127 vs truth 0.117; linear AR 0.034) with stable margins. For temperatures the full-state
  memory flow under-persists, and becomes unstable when trained longer (sd ×1.3–1.6). Chain-of-Forward, in both the
  fresh-sample and the one-step-estimate variants, did not fix it.

## Step 1 — rain channel (pr slot = latent v = 3)

Where: `src/climx/mvx.py` simulate loop (≈ l. 860–905). Per day, `z = mu + sig * eps`. The pr slot's `eps[3]`
is the innovation. Wet/dry comes from the occurrence chain (`wet_y`), and `marg.to_value` maps the pr latent to
amounts on wet days. The ring buffer `ring` holds the last `RING = MAX_LAG + 1` days of z, so a 30-day memory
window is available as `ring[(t-30..t-1) % RING]`.

1. **Training data** (`scripts/run_mvx.py` `_fit_sub` / `_fit_finish`):
   - at the pooling points, also save the past 30 days of the 4 latents (from `z`, the hist + SSP latents in
     `_fit_sub`), keyed by (series, day);
   - the target is mvx's own standardized residual `resid[:, 3]`, the same quantity the simulator draws as
     `eps[3]`, so training and simulation see the same thing (unlike the CV expert views used for v1–v5);
   - pooling samples carry series / u / d, so the window can be gathered there.
2. **Model:** the `MemFlow` from `scripts/mem_proto.py` (L = 30, d = 64, 2 layers), with a 1-D target (pr residual)
   and the 4-variable memory. Train on the GPU in the subprocess, as the existing flow does
   (`src/climx/mvx_flow.py` `train`).
3. **Simulator:** for slot 3 only, `eps[3] = memflow.sample(memory(ring window), …)`, run on the GPU in the
   forked workers (lazy CUDA, as `FlowSampler(device="cuda")` does). Then apply the rank step over realizations,
   as `_rket` does but for pr only. This is optional: the `_rke` result says ranking pr hurt Rx5day, so test with
   and without.
4. **Acceptance before scoring:** dump8-style run (`--dump-daily 8`, every 32nd cell) → `tail_dep_sim_vs_truth.py`.
   Heavy-rain λ should move toward the truth (0.096 at q = 0.01), with pr lag-1 / lag-3 and wet-day statistics
   unchanged. Only then score on SSP1-2.6 paired seeds (controls `_rket` 0.0235 / 0.0238).

## Step 2 — temperatures (after step 1)

mvx keeps its mean. Memory drives only the spread and skew of `eps[0..2]`: a parametric sinh-arcsinh or
heteroscedastic Gaussian with sd = f(memory), renormalised to unit marginal variance. This is the
heteroscedasticity measured at 15:57 (residual sd ×1.13–1.43 after 2 % tail days).
Acceptance: tasmin / tasmax λ toward the truth, lag-1 / lag-3 not above the current sim, sd ≈ 1.

## Naming

`_mfpr` (memory flow on pr) and `_mfts` (memory scale on temps), plus the L / d knobs if they differ from the
defaults. Document the codes in the README name table when they are added.

## Status 2026-12-01 21:27 (details in JOURNAL.md 18:10 → 21:16)

| arm (SSP1-2.6 stride 8, n100, seed 0; all with the temperature rank step) | score | vs `_rket` 0.0235 |
|---|---|---|
| `_mf30` (pr memory flow, residual on mvx's mean) | 0.0211 | −0.0024 |
| `_mf30m` (+ moment matching per cell-day) | **0.0226** | −0.0009 |
| `_mf30c` (memory reads training-coded rain history) | 0.0207 | −0.0028 |
| `_mf30mw0p5` / `_mf30mw0p25` (weight 0.5 / 0.25) | running | — |
| `_hs` / `_hsm` (temperature spread, + odd mean term) | 0.0194 / 0.0182 | −0.0041 / −0.0053 |

What is established:
- The memory flow is calibrated on its own training data (draws match the target to the 99.9 % quantile).
- In the simulator it matches lag-1 heavy-rain persistence (gap closed), but over-persists at lags 1–4. As a result
  Rx5day goes from too dry to too wet and its per-cell error spread grows by 45 %.
- Feeding it training-coded history makes the overshoot worse (Rx5day early-period bias +3.3 mm). So the mismatch
  is real but is not the cause. Likely cause: the flow is a residual on top of mvx's mean. In training that mean saw
  the same history the flow saw; in the simulator it does not, so the split of persistence between mean and flow
  breaks.
- Temperature persistence through a lag-1 spread factor fattens the annual extremes, and adding the reversion term
  cancels the gain. Parked (user's call).

## Next formulation if the weight curve does not beat 0.0235: `_mfi` (one model for wet-day intensity)

- **Target:** the wet-day intensity normal score zu, i.e. the amount latent before occurrence is encoded. Recover it
  from the cache latent as zu = ndtri((Φ(z) − dry_p) / wd), on wet training days only.
- **Conditioning:**
  - the past 30 days of all 4 latents, training-coded;
  - the past 30 days' wet/dry flags (explicit token feature);
  - today's temperature innovations;
  - day of year.
- **Simulator:** on chain-wet days the pr intensity rank is the flow draw directly. mvx's pr mean is not used;
  its pr AR is weak anyway (latent lag-1 ≈ 0.07). On dry days nothing is drawn. The memory buffer is training-coded
  with the chain's wet flags.
- **Why this should fix the double counting:** the history is seen once, by one model, in both training and
  simulation.
- **Needs:** dry_p / wd per pooling point. That is `marg.wet_daily(key, u)[d, cell]`, available in `_fit_sub`
  where the latents are built.
- **Acceptance:** the lag 1–5 heavy-rain λ table (experiments/mvx/analysis/pr_lagk_sim_vs_truth.py) against
  the truth 0.121 / 0.040 / 0.027 / 0.024 / 0.023, Rx5day early bias ≈ 0, then the stride-8 score vs `_rket`.

## Cost note

Memory-flow sampling makes a stride-8 run ~60–75 min at 5–6 workers. The GPU fills at about 2 GB per worker, and
workers keep their CUDA context until the job exits, so at most about 2 memory-flow jobs fit at once.

## Built 2026-12-01 22:30: `_mf<L>i` (`--memflow 30 --memflow-int`, needs `--occ`)

- Training: wet pooling points only (cache pr latent above that day's z*). Target zu = ndtri((Φ(z) − Φ(z*)) / (1 − Φ(z*))).
  Window = the 30 cached (training-coded) latents + a wet flag per day (latent above that day's z*), so tokens are 5-wide.
  xc = today's 3 temperature residuals + day of year, unchanged.
- Simulator: on chain-wet cells, z_pr = the flow draw (to_value reads Φ(z_pr) as the intensity rank). Dry cells keep
  mvx's draw, which has no effect on amounts. The memory buffer is training-coded pr + the chain's wet flags; burn-in
  flags use the first year's thresholds.
- Code: mvx.py `MEMFLOW_I` / `MEM_ZS` / `Samples.zs` / `accumulate(zstar=)`; run_mvx.py `_fit_finish` branch; the
  mvx_memflow input width now comes from the data (`n_in` in the checkpoint, default 4).

## Status 2026-12-02 01:16 — `_mfi` line (SSP1-2.6 stride 8 n100, all with `_rket`; control `_rket` 0.0235 / 0.0238)

| version | what changed | s0 / s1 | read |
|---|---|---|---|
| `_mf30i` | one memory model draws wet-day intensity (window: 4 latents + wet flags; xc: same-day temps) | −0.0275 / −0.0246 | defect: same-day temperature conditioning, −0.12 sd draw bias in the sim |
| `_mf30ix` | no same-day temps | 0.0193 / 0.0176 | persistence below the baseline (λ1 0.075); temperature history also does not transfer |
| `_mf30ixr` | rain-only window (pr latent + wet flag) | 0.0198 / — | λ1 0.104 (truth 0.121, baseline 0.089), lags 2–5 at truth; amounts 2–4 % light |
| `_mf30ixrm` | + moment matching over wet realizations per cell-day | 0.0227 / 0.0229 | amounts fixed; Rx5day per-cell scatter 7.9–8.3 vs 5.7; extra error vs true persistence Spearman −0.71 |
| `_mf30ixrcfm` | + the cell's own rain-persistence features (rho_ww, P(wet|wet), wet frac; training scenarios, shrunk k0=50) | running | val loss 1.481 vs 1.508 without |

Lesson for every flow in this simulator: condition only on quantities whose joint law in the simulator equals the
training law. The wet/dry chain is independent of temperature, so any temperature input (same-day or history) breaks.
Tools: experiments/mvx/analysis/{pr_lagk,pr_check}_sim_vs_truth.py (dumps), rx5_err_vs_persistence.py (per-cell).
