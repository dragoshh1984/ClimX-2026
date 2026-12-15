# ClimX-2026 — experiments archive

This branch keeps every experiment (code, journals, leaderboards, queue scripts). The clean final solution is on `main`.

## Branches

- `main` — the final solutions only (idxfit v13, LB 0.10256; the pangolin quantile-shift family it builds on).
- `experiments` — this archive; it contains the full `aside/roggi` history.
- `aside/roggi` — rough port of the ROGII 2026 final solution (members → shrinkage gate → correctors) to the lite grid. See `experiments/roggi/JOURNAL.md`. Negative on the lite proxy; kept for reference.

## Transformer solutions (`aside/roggi`)

Transformer over all forcing inputs with AR6-map queries (4 variants), in two families: quantile
mapping of `pangolin`'s donor years, and a direct autoregressive daily generator. See
`experiments/tformer/README.md`; results in `experiments/tformer/LEADERBOARD.md`.

## Sequence generator `seqgen` (`aside/roggi`)

Forcing-conditioned semi-Markov precipitation generator from real days (per cell: state-matched successor resampling
with real-block continuation, donor-year kernel, optional forced logit tilt of the transitions, wet-day quantile map).
Scored as the precipitation side of the field-level hybrid with idxfit v10's temperature (`_Tv10`). Name parts,
journal and leaderboard: `experiments/seqgen/JOURNAL.md`, `experiments/seqgen/LEADERBOARD.md`; code
`src/climx/seqgen.py`, `scripts/run_seqgen.py`.
