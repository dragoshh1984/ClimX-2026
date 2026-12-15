"""Neutral LOSO evaluation harness for new emulator designs (stride-4 land cells, full-resolution metric).

    from eval_harness import load_fold, indices, score
    D = load_fold("ssp370")                  # held-out scenario; training = historical + the other two SSPs
    idx = indices(fields)                    # fields: var -> (86, 365, C) daily 2015-2100 for D.cells -> index -> (86, C)
    res = score("myname_s0", D, mean_idx)    # unweighted mean over realizations of idx; writes run dir, returns dict

Data in D (training only; the held-out scenario's fields/indices are never exposed except inside score()):
  D.fold, D.train            held-out key, training SSP keys (historical is shared by all scenarios)
  D.n_cells                  C = 6963 land cells (every 4th longitude of the 192x288 grid; lat/lon/region below)
  D.lat, D.lon, D.region     (C,) degrees north, degrees east (0-360), AR6 region id 0..45
  D.hist[var]                (165, 365, C) daily 1850-2014 (var in tas, tasmax, tasmin [K], pr [mm/day])
  D.ssp[s][var]              (86, 365, C) daily 2015-2100 for each TRAINING SSP s
  D.gmt[key]                 (251,) true annual global-mean tas anomaly vs 1850-1900, keys = training SSPs (1850-2100)
  D.forcing[key]             global annual forcings 1850-2100 for ALL keys incl. the held-out one and ssp245:
                             lnCO2, CH4, N2O, CFC11eq, CFC12, F_ghg (W/m2), gSO2, gBC, gOM (global emissions)
  D.local[key]               (251, C, 6) per-cell aerosol emissions SO2/BC/OM: log1p(emission / training mean),
                             raw and 4-year exponential memory (all keys)
  D.ghat[key]                (251,) an emulated GMT from the forcings (two-box energy-balance fit on training rows);
                             optional to use - you may build your own from D.forcing
Calendar: every ClimX file has 364 days in 2014 and 2100 (31 Dec missing). The arrays here are padded to 365 by
repeating 30 Dec; indices() drops 31 Dec 2100 exactly as the truth does - keep your fields 365 long.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as _R  # noqa: E402  (data loading only)
import run_tformer as _RT  # noqa: E402  (fold data + scorer only)
from climx import tformer_data as _TD  # noqa: E402

_RT.CAL364 = True
CACHE, FULL_CACHE = Path("outputs/tformer/cache"), Path("data/full_cache")
RUNS = Path("outputs/tformer/runs")


@dataclass
class FoldData:
    fold: str
    train: list
    n_cells: int
    lat: np.ndarray
    lon: np.ndarray
    region: np.ndarray
    hist: dict
    ssp: dict
    gmt: dict
    forcing: dict
    local: dict
    ghat: dict
    _F: object = None
    _thr: dict = None
    _truth: dict = None


def load_fold(fold: str, smoke: bool = False) -> FoldData:
    if fold not in _R.SSPS:
        raise ValueError(f"fold must be one of {_R.SSPS}")
    P = _R.prepare(Path("data/lite"))
    F = _RT.Fold(fold, CACHE, FULL_CACHE, P, torch.device("cpu"), smoke)
    G = _RT.GData(F)
    keys = list(_R.SSPS) + [_R.TEST]
    thr, truth = _RT.load_truth_thr(F)
    return FoldData(fold, F.train, F.n_cells, F.lat, F.lon, F.region, G.hist, {s: G.ssp[s] for s in F.train},
                    {s: np.asarray(P["gmt_raw"][s]) for s in F.train},
                    {k: _TD.combined_forcing(FULL_CACHE, k) for k in keys},
                    {k: _TD.local_tokens(CACHE, k, F.loc_scale)[:, :F.n_cells] for k in keys},
                    dict(F.ghat), F, thr, truth)


def indices(fields: dict, cells: slice | np.ndarray = slice(None), D: FoldData | None = None,
            thr: dict | None = None) -> dict:
    """fields var -> (86, 365, c) for the cells `cells` of D (thresholds are the truth's 1961-1990 base-period ones).
    Returns index -> (86, c), official definitions (TXx/TNn in K), 2100 on the 364-day calendar."""
    if thr is None:
        thr = {k: a[:, cells] for k, a in D._thr.items()}
    return _RT._indices(fields, thr)


def score(name: str, D: FoldData, mean_idx: dict, info: dict | None = None) -> dict:
    """mean_idx: index -> (86, C) unweighted realization mean for all D cells. Writes
    outputs/tformer/runs/<name>/<fold>/{pred,score}_<fold>.* and returns the score dict
    (score = mean over 15 indices of region-wise nNSE; also hard / typical cohorts, per_index)."""
    out = RUNS / name / D.fold
    out.mkdir(parents=True, exist_ok=True)
    _RT.score_and_save(D._F, out, {k: np.asarray(v, np.float32) for k, v in mean_idx.items()}, info or {},
                       D._truth, time.time())
    import json
    return json.loads((out / f"score_{D.fold}.json").read_text())
