# Stratum A — what the competition itself shows (kernels, forum, leaderboard), 2026-12-13

Read-only pass. All 20 public main-track kernels were pulled with `kaggle kernels pull` into
`/tmp/claude-1000/s/462485433618/scratchpad/kernels/` (one directory each). They were read as text and never run. The forum was
read in full with `kaggle competitions topic-messages climx-main-track <id> -n -1 --format json`, which returns
complete comment bodies (`topics show` truncates them). The leaderboard CSV was downloaded 2026-12-13 07:32 UTC.
Nothing was submitted. Earlier passes, which are not repeated here: `experiments/tformer/RESEARCH_leaders.md`
(11-25), `RESEARCH_leaders_2.md` (11-29), `research/IDEAS_2026-12-04*.md` §Kaggle.

## 0. Plain summary
- **The main news is in the forum, not in the kernels.** Since 12-04 the organizers have answered six questions.
  One of them (757704, 12-08) says that an emulator which draws a **fixed share of its realizations from procedure A
  and the rest from procedure B is a single valid emulator**. This removes most of the project's "grey zone": two
  of our pipelines can now be mixed at the realization level, as long as the share is one constant for every year,
  cell and index, and it is chosen on training scenarios. Other new rulings: template years may be chosen per cell,
  the same-year share is allowed in any year, public elevation data is allowed, the published forcing formulas
  count as physical constants, and medians over realizations are banned.
- **No public kernel beats us.** The best public notebook family (Moran Zavdi, 12-12) is a simpler version of our
  analog pipeline. Its native 3-fold LOSO is 0.0318 / 0.1749 / 0.2122 and the team's LB is 0.09890. Ours is
  0.0475 / 0.1822 / 0.2202 (stride 4), LB 0.10256. Almost all of its knobs are already in our journal.
- **Leaderboard shape:** 444 teams. 1 team is at ≥ 0.12, 4 at ≥ 0.11, 54 at ≥ 0.105, 101 at ≥ 0.1025 and 168 at
  ≥ 0.100. Kakapo is rank 101 (0.10256). New this week: **SajayR, 0.11726, rank 2, with only 3 submissions
  (12-11)**. A team with that few submissions cannot have tuned to the LB, which points to a structurally different
  method. Nothing about it is public.

## 1. Sources
Kernel URL = `https://www.kaggle.com/code/<ref>`. Thread URL = `https://www.kaggle.com/competitions/climx-main-track/discussion/<id>`.
Kernel votes are as of 12-13. "Team LB" is the author's team best on the current LB, not necessarily that kernel's score.

| source | title | date | votes | team LB | contribution |
|---|---|---|---|---|---|
| moranzavdi/climx-cli08-native-analog-emulator | CLI08 Native Analog Emulator | 12-12 | 2 | 0.09890 | **New.** Native analog + pattern delta. Native 3-fold LOSO table with ablations: exponential-tilt kernel, delta shrink, smoothed GMT residual, M-saturation curve |
| moranzavdi/climx-native-analog-emulator-lb-0-09240 | Native Analog Emulator, LB 0.09240 | 12-12 | 0 | 0.09890 | **New.** Base version (M=200, b=0.5 K). Per-index native nNSE on SSP3-7.0 |
| arsen123/climx-native-gmst-analog-emulator | Native GMST Analog Emulator | 11-25 | 3 | 0.10017 | arsen v7 (covered in RESEARCH_leaders*) |
| arsen123/climx-native-daily-delta-scenario-validation | Native Daily Delta | 11-19 | 0 | 0.10017 | arsen v1, spatially smoothed coefficients (covered) |
| attentionjp/notebooka715de674a | (untitled) | 12-01 | 1 | 0.06061 | hist-base cycled years + var_scale (covered 12-04) |
| maverickss26/climx-sota-main-track | distributional pattern scaling + weather resampling | 10-10 | 1 | – | 25-level quantile ridge + PIT mapping, tail-width extrapolation, **dry-day tie-break by dry-spell depth**, lite→LB offset |
| rishabhbafnaiiitd/extreme-aware-climate-model-emulation-kickstart | "Gold SOTA" Distributional Pattern Scaling | 11-05 | 4 | – | near-copy of maverick (29 levels, 48 members), claims ">0.105" with no evidence |
| rishabhbafnaiiitd/sota-climx-high-res-extreme-climate-emulator | High-Res Extreme Climate Emulator | 11-03 | 0 | – | pattern scaling + delta mapping, 54 members |
| honghanhhh/climx-baseline-lb-0-03368 (and masakane fork) | Baseline LB 0.03368 | 10-08 | 26 | 0.10683 | full-res delta mapping. Coarsening the true indices 2× scores −0.29 |
| giswlh/climateweaver-quantile-ridge-weather-mapping | ClimateWeaver | 10-20 | 10 | 0.03697 | quantile ridge on CO2 + cube-root pr quantile mapping |
| obstacledeveloper/anything, …/climx-rank-1-sota-emulator | Anything / Rank 1 SOTA | 11-12 | 10 / 6 | 0.10487 | index-map kernel mean, per-index blends (**banned**) |
| vikramtiwari/climx-native-192x288-truth-extractor | truth extractor | 10-22 | 0 | 0.10426 | writes training-run index maps (tool) |
| franciscoangulo/climx-d01-daily-quantile-research-audit, …-reproducibility-audit | D01 audit | 11-10/15 | 1/0 | 0.09924 | quadratic-GHG daily tasmax quantile study, result pending. Entries 0.03070 / 0.02852 |
| avikdas567/pinn-clim-deep-noresm2-mm-daily-extremes-emulator | PINN-Clim | 10-17 | 18 | −0.58722 | deep multi-task net (negative example) |
| chaitanyajamble/…-1, …-2 | Extreme-aware emulation 1/2 | 10-09 | 4/2 | – | early starter code, no method content |
| farhanagilalmunzid/notebookfcca98bc61 | (untitled) | 11-24 | 0 | – | lite climatology (≈0) |
| UQ track: avikdas567/deep-climate-emulation-quantile-uq-for-extremes | Quantile UQ | 10-18 | 10 | – | not pulled: same author as the −0.587 entry |
| thread 757704 | per-index generator choice → **12-04 and 12-08 follow-ups** | 11-10…12-08 | | | per-cell template years OK; **fixed-share mixture of two procedures = one emulator** |
| thread 748292 | averaging / smoothing / bias correction of index maps (+12-04 follow-up) | 10-11…12-04 | | | **median or self-weighted realization summaries banned** |
| thread 751312 | synthetic data and physics models (+12-04 follow-up) | 10-21…12-04 | | | **published forcing expressions (5.35 ln C/C0 etc.) = physical constants, allowed** |
| thread 764116 | draws per latitude band, different N per variable | 12-02/12-04 | | | both allowed |
| thread 765349 | same-year templates in 2018; top-6 fallback | 12-06/12-08 | | | **same-year share allowed in any year** if fixed and training-validated; 2nd selected submission checked if 1st fails |
| thread 766102 | public non-climate datasets | 12-08/12-09 | | | **public static elevation / land-sea mask (ETOPO, GMTED, SRTM) allowed**; NorESM orog/sftlf, ERA5 and climatologies banned |
| thread 764979 | reproducibility packages for top 6 | 12-04 | | | GitHub repo (MIT/Apache) shared with OscarPellicer by 12-15, grace to 12-22; inference ≤ 24 h, ≤ 80 GB accel, ≤ 256 GB RAM; must save daily fields; fixed seeds |
| thread 764830 | failed reproducibility | 12-04 | | | teams move up; every top-3 entry checked |
| threads 759538, 759521, 759444, 757634, 756766, 752230, 750174, 739774 | earlier rulings | | | | unchanged (see CLAUDE.md) |
| https://ipl-uv.github.io/ClimX/ | challenge site / FAQ | | | | "training-scenario indices may be used in losses (e.g. a differentiable approximation)"; huss/psl/sfcWind are provided targets |
| leaderboard CSV (`kaggle competitions leaderboard -d`) | | 12-13 | | | shape above; top 5: KAIST CILAB 0.12458 (10-02, 5 subs), SajayR 0.11726 (12-11, 3), Julien Lafrance 0.11072 (66), mkai1981 0.11053 (56), adversarial looper 0.10891 (96) |

## 2. Catalogue
Evidence grade: **A** = author-reported, honest held-out-scenario validation; **L** = LB only; **C** = claim without
numbers (organizer rulings are C: they change what is allowed, not the score). "Project status" says whether the
technique is already in our journals.

| id | technique | mechanism | claimed effect | grade | rule risk | project status | source |
|---|---|---|---|---|---|---|---|
| A-01 | **Fixed-share mixture of two generation procedures** (e.g. s·R realizations from idxfit v13 and (1−s)·R from qshift/mvx/seqgen) | Realization-level mixing gives an index mean equal to s·E_A + (1−s)·E_B with no per-cell weights. It gains when A and B have decorrelated per-cell errors | none (ruling) | C | **ok per 757704 (12-08)**, if s is one constant over all years, cells and indices and is chosen on training scenarios (LOSO / inner). This supersedes the CLAUDE.md grey zone for *constant* shares; per-cell or per-index shares remain banned | NEW as a submission option. Roggi equal-mean / NNLS existed only as local experiments on older members | [757704](https://www.kaggle.com/competitions/climx-main-track/discussion/757704) |
| A-02 | Per-cell template-year choice: per-cell or per-region kernel width / candidate set, fitted on training | Lets the donor kernel be broad where the bank brackets the target and narrow at the edges, per cell | none | C | ok per 757704 (12-04): "including choosing template years per cell with settings fitted on the training scenarios" | partly: `_ancr` is per region, `kwarpx/kwarpn` are per year. Per-cell bandwidth is untried | [757704](https://www.kaggle.com/competitions/climx-main-track/discussion/757704) |
| A-03 | Different N for temperature and precipitation; different draws per latitude band | Raise the pr realization count (pr indices carry realization noise) without paying for temperature renders | none | C | ok per 764116 | knowledge new; the submit path uses one N | [764116](https://www.kaggle.com/competitions/climx-main-track/discussion/764116) |
| A-04 | Same-year template share beyond 2017 (any year) | Branch-point shared state, decaying share fitted on training | none | C | ok per 765349 (fixed, training-validated share) | `anc/ancm` anchor mostly in 2015; extension to later years untested | [765349](https://www.kaggle.com/competitions/climx-main-track/discussion/765349) |
| A-05 | Public static elevation (ETOPO/GMTED/SRTM) as a cell descriptor | Lapse-rate / snow-line structure for pooled coefficient nets and shrinkage priors; 0 °C-threshold cells | none | C | ok per 766102; NorESM orog/sftlf banned. The data or a download script must ship in the package | NEW. idxfit JOURNAL L964: "No land fraction or elevation exists in the data" | [766102](https://www.kaggle.com/competitions/climx-main-track/discussion/766102) |
| A-06 | Published ERF formulas (Myhre CO2/CH4/N2O, halocarbon coefficients) in the GMT model | Physical constants; EBM parameters fitted on ClimX | none | C | ok per 751312 (12-04). Resolves the SYNTHESIS "rule note" on `ghg_forcing` | resolves an open grey item | [751312](https://www.kaggle.com/competitions/climx-main-track/discussion/751312) |
| A-07 | Exponential tilting of the donor kernel so the weighted mean donor GMT equals the target, λ capped | Removes donor-density bias (pool denser at cool GMT, ≈0.45 K cold by 2100 at b=0.8 K), which allows wider kernels | lite 3-fold mean at M=200: 0.1957 / 0.1955 (2 seeds) vs 0.1945 / 0.1944 untilted, +0.0012; width 1.0/1.2/1.6/2.0 K → 0.1952/0.1957/0.1952/0.1948 | A (lite; the project has measured lite LOSO as misleading) | ok | covered: idxfit `t<N>` tilt | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-08 | Smoothed common forced-GMT residual (21-y window, mean over training SSPs) added to every forced curve | The forced model runs 0.05–0.1 K cold early in all SSPs, so a shared correction applies | native M=100 (b0.8, share0.5, shrink0.9): 126 0.0305→0.0318, 370 0.1739→0.1749, 585 0.2109→0.2122 (+0.001…+0.0013) | A | ok (fitted on training SSPs) | covered: gmtsm21 (GMT fitted to 21-y smoothed truth) | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-09 | Temperature delta shrink s=0.9 + same-year share 0.5 (2015, τ=3 y) + b=0.8 K (applied together) | James–Stein shrinkage of the noisy pattern; branch-point anchor | native M=100: 126 0.0255→0.0305 (+0.005), 370 0.1723→0.1739, 585 0.2081→0.2109 | A | ok | covered: κ / `_ampmsb`, `anc` | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-10 | Kernel width sweep | bias/variance of the donor pool | native SSP3-7.0 M=200: b 0.3 / 0.5 / 0.8 K = 0.1699 / 0.1742 / 0.1743 | A | ok | covered (h sweeps) | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-11 | Realization count M | Monte-Carlo noise of the index mean | lite 3-fold 0.1928 / 0.1945 / 0.1950 / 0.1951 at M=100/200/400/1600 (saturates ≈400); native 370 0.1723 (M100) vs 0.1742 (M200) | A | ok | covered (memory: score ≈ a − b/R) | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-12 | Template-major rendering (decode each donor year once, apply to every (target year, member) that drew it) | I/O ≈ one pass over the pool, independent of M; M=800 in 2.5–3 h on 4 CPUs | runtime only | – | ok | engineering; relevant to the 24 h reproducibility limit | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-13 | Aerosol-state and warming-rate (STITCHES-like) kernel terms; multi-predictor (GMT + aerosol) pattern slopes | Match donor aerosol / rate as well as level | in code, disabled, no numbers | C | ok | rate-aware kernel listed in emulator_sota #3; status unclear in the journals | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-14 | Donor centering (remove a share of the donor's monthly anomaly vs the forced fit) | Removes the shared IV of the drawn pool | in CLI08 code (disabled); arsen v7 used 0.5 | C | ok | **tested and lost**: `_ctr0.5` 3-fold −0.0010 (tformer JOURNAL 01:39) | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-15 | Distributional quantile ridge (25–29 tail-dense levels, ±30-d windows, circular DOY blending) + PIT mapping of template days; outside q01/q99, extremes carried as "number of local tail widths beyond the outer knot" | The tail shape changes with forcing beyond the mean and sd | none (rishabh claims ">0.105" with no evidence) | C | ok | mostly covered (qshift QDM, `_tqd`, `lv15`, `_tail`). Tail-width-unit extrapolation beyond the outer knot is a specific variant | [maverick](https://www.kaggle.com/code/maverickss26/climx-sota-main-track), [rishabh](https://www.kaggle.com/code/rishabhbafnaiiitd/extreme-aware-climate-model-emulation-kickstart) |
| A-16 | **Dry-day tie-break by dry-spell depth** in the pr PIT: zero days are ranked by distance to the nearest wet day, so the days next to rain turn wet first when wet-day frequency rises, and the deepest dry days stay dry | Keeps the CDD/CWD spell structure while the wet-day frequency changes, instead of random tie-breaking | none | C | ok (fields) | NEW as a mechanism. Our multiplicative pr warp never changes occurrence; precip-oracle headroom was only ≈ +0.0016 total, so the upside is small | [maverick `qmap.dry_coords`](https://www.kaggle.com/code/maverickss26/climx-sota-main-track) |
| A-17 | Own numba index engine with the Rx5day 4-day carry-over across the year boundary, GSL hemisphere rule, R95p in flux units | Exactness vs `indices_xclim.py` (≤1e-5) | verification only | A | ok (748292: reimplementation allowed) | covered (torch mirror, seqgen verify) | [0.09240 kernel](https://www.kaggle.com/code/moranzavdi/climx-native-analog-emulator-lb-0-09240) |
| A-18 | Full-resolution pipeline (lite is fatal) | Per-cell offsets dominate nNSE | lite LOSO +0.23 → LB −0.45; true indices coarsened 2× → −0.29, 3× → −0.47 | A | ok | covered | [maverick](https://www.kaggle.com/code/maverickss26/climx-sota-main-track), [honghanhhh](https://www.kaggle.com/code/honghanhhh/climx-baseline-lb-0-03368) |
| A-19 | LOSO→LB mapping reported publicly | calibration | "native LOSO ≈0.14 ↔ LB ≈0.10"; Moran 3-fold 0.1396 → team LB 0.0989 | A/L | – | consistent with our bracket (memory: full-res LOSO tracks LB) | [CLI08](https://www.kaggle.com/code/moranzavdi/climx-cli08-native-analog-emulator) |
| A-20 | Index-map losses via a differentiable approximation | Train the field model on index error | none | C | ok (FAQ) | covered (idxfit) | [ClimX site](https://ipl-uv.github.io/ClimX/) |
| A-21 | Distributional emulator mapping 1961–2014 historical day sequences by quantile position (Andri Amaro) | Realizations = historical sequences | team LB 0.10737 | L | ok (748292, 10-19) | covered (`histbase` −0.02…−0.03, `NEXT_STEPS_diverge`) | [748292](https://www.kaggle.com/competitions/climx-main-track/discussion/748292) |
| A-22 | Quadratic GHG terms in the daily tasmax quantile model | curvature of the forced response | pending, no result | C | ok | covered (g² in spec) | [D01](https://www.kaggle.com/code/franciscoangulo/climx-d01-daily-quantile-research-audit) |
| A-23 | Median or per-cell self-weighted summary over realizations | robust aggregation | – | – | **breaks rule 3** (748292, 12-04: "medians or weighted means are not allowed") | do not build | [748292](https://www.kaggle.com/competitions/climx-main-track/discussion/748292) |
| A-24 | Kernel-weighted mean of training index maps; per-index blend of submissions | direct index prediction | team LB 0.10487 | L | **breaks rules 1, 3, 4** | do not build | [anything](https://www.kaggle.com/code/obstacledeveloper/anything), [rank-1](https://www.kaggle.com/code/obstacledeveloper/climx-rank-1-sota-emulator) |

## 3. What did NOT work (reported with numbers)
- **Lite-resolution submissions:** lite LOSO +0.23 → LB −0.45 (maverick). Even the true indices score −0.29 after a 2×
  coarsen + upsample (honghanhhh).
- **Narrow kernel:** b = 0.3 K gives 0.1699 vs 0.1742 at 0.5 K (native SSP3-7.0, M=200; Moran).
- **Wide kernel without tilt:** lite 3-fold 0.1948 at 2.0 K vs 0.1957 at 1.2 K with tilt (Moran).
- **Low M:** M=100 is 0.0019 below M=200 on native SSP3-7.0 (Moran).
- **Deep multi-task PINN emulator:** team LB −0.587 (avikdas567).
- **Smooth-field regressors** (official FFNN/GNN-style baselines): negative scores of −0.4…−0.8 per the maverick and
  rishabh write-ups (claim, no table).
- **D01 quantile entries:** 0.03070 (64 members) / 0.02852 (32 members) (francisco).
- **Our own check of an arsen-v7 knob:** donor centering 0.5 cost −0.0010 over 3 folds (tformer JOURNAL).

## 4. Where this leaves us
- The public kernels hold nothing that beats v13, and every Moran knob is already in our journals with an equal or
  better variant. There is still a **~0.015 gap to rank 2–4 (0.110–0.117)**, and one of those teams got there in 3
  submissions, which suggests a structurally different method. Nothing public explains it.
- The actionable novelty is regulatory. **A-01** (a fixed-share mixture of two of our own pipelines) is now explicitly
  legal. It is the only lever here with a measurable path: compute s·E_A + (1−s)·E_B from existing LOSO index maps
  (an analysis-only proxy for the realization mixture), pick s on the training folds, and then render the
  mixture as one emulator. The decorrelation, not the members' standalone scores, decides whether it gains.
  Note that the earlier pre-check found every pr index and CSDI worse in each other generator than in the donor
  rendering (tformer JOURNAL L1524). That argues for a mixture of two **donor-based** variants (e.g. different
  kernels or feature specs) over a qshift–mvx mixture.
- CLAUDE.md's grey-zone paragraph should be updated to cite 757704 (12-08). The constant-share mixture is allowed;
  per-cell and per-index shares are still banned. This is the user's call.
