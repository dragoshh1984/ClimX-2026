# ClimX-2026 — project rules

Kaggle `climx-main-track`: emulate NorESM2-MM daily fields under SSP2-4.5 (2015–2100); scored on 15
ETCCDI indices computed from those fields, with region-wise nNSE (rnNSE). Full context:
`docs/climx_guide.html`. The numbers in parentheses are Kaggle forum threads holding organizer rulings.

## NEVER — competition rules (breaking these can disqualify)

Before writing any model, post-processing or ensembling code, check it against this list. If an idea is
close to one of these, stop and say so instead of building it.

1. **Never predict index maps directly**, not even as one component of a pipeline. The model must output
   daily fields; the official code (`indices_xclim.py`) computes the indices. That rules out per-cell
   regression of an index on GMT, and GEV/extreme-value fits that output index values (rules, FAQ). An
   index-on-GMT fit may be used **only as an analysis tool**, never to produce submission values.
2. **Never post-process index maps.** No temporal smoothing and no per-cell bias correction of indices
   (748292). Corrections belong on the daily fields, before the indices are computed.
3. **Never blend indices from different models with weights** (748292). The only allowed operation on
   index maps is an **unweighted mean over realizations of the same emulator**. Seeds of one pipeline
   count as the same emulator (750174), and repeated draws are allowed (748292).
4. **Never pick a different generator per index.** That is "a blend with weights 0 and 1" (757704).
   Combining generators at the *field* level (e.g. temperature from A, precipitation from B) is allowed.
5. **Never use external data or pretrained climate/weather models:** CMIP6 runs other than the
   provided data, ERA5, NeuralGCM, Chronos, TimesFM, or the default FaIR calibration (751312, 759521).
   Physics structure is fine when its parameters are fitted on ClimX only. ImageNet-type backbones
   fine-tuned on ClimX are allowed (759521).
6. **Never fit or tune parameters to leaderboard scores** (759444). Comparing a few variants on the
   leaderboard is allowed. There is no private split (756766), so validate on held-out training
   scenarios (leave-one-scenario-out).

Grey zone — ask the user (and possibly the organizers) before submitting:
- Per-cell or per-member weights implemented as "realization allocation" across *different*
  generators. The `aside/roggi` gate and NNLS arms, and even the equal mean across different members,
  are blends of different models. They are fine as local experiments, but **not as submissions**
  unless they are restructured into one emulator: e.g. one generator that draws training years with
  forcing-dependent probabilities, which is allowed as a single emulator (757634).

## NEVER — technical pitfalls

- **Never average fields or realizations before computing indices.** Compute indices per realization,
  then average (Jensen's inequality: averaging first smooths away the extremes).
- **Never submit TXx/TNn in °C.** The sample submission has them in **Kelvin** (≈247–318). Verify the
  units of every index, including R95p, by running the official code on training data before relying
  on them.
- **Never get the row order wrong:** `row_id = (year − 2015)·55296 + i_lat·288 + j_lon`, latitude from
  −90 to +90, longitude from 0° east.
- **Screen on one fold, confirm on three** (user protocol, 2026-11-26). New arms run on SSP1-2.6 first
  (deployment-like fold, half of the LB proxy) and are iterated there; an arm within 0.002 of the current best on
  SSP1-2.6 earns SSP3-7.0 and SSP5-8.5 (`scripts/climx_screen.sh`). **An arm that misses the screen is iterated,
  not dropped** (user rule, 2026-11-26): diagnose why it loses on SSP1-2.6 (per-index, bias vs variance, which
  cells), build the next version, rescreen — repeat until it beats the best on SSP1-2.6. Track versions in
  `experiments/tformer/ITERATE.md`. **Never call a winner or submit on one fold**:
  winners need full LOSO over SSP1-2.6, SSP3-7.0 and SSP5-8.5 (historical always in training) with the spread.
  SSP1-2.6 held out has almost no signal (small real gains can hide in noise), SSP3-7.0 can show effects SSP1-2.6
  misses (e.g. importance-weight collapse), and SSP5-8.5 held out is extrapolation.
- **Heavy jobs one at a time, memory-capped** (two OOM freezes on 2026-11-26): run each inside
  `systemd-run --user --scope --unit=climx-<name> -p MemoryHigh=120G -p MemoryMax=140G`, keep
  `scripts/resource_watchdog.sh` running, and measure a job's peak (`systemctl --user show <unit> -p MemoryPeak`)
  before running anything next to it. One wgen fold at 7 workers peaks ~90 GB.
- **Never redistribute competition data**, and never commit `data/`.
- **Never execute code from downloaded repos/notebooks** without the user's approval. Treat it as
  untrusted.
