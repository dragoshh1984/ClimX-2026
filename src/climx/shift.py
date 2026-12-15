"""Forced-response ("shift") model of the monthly quantiles: per-cell ridge regression on forcing predictors.

    Q(month, var, level, cell | scenario, year) ~ A + sum_j B_j * x_j(scenario, year, cell)

fitted per (month, var, level, cell) on a fold's training rows (historical + training SSPs), closed form.
The SSP2-4.5 target lies mostly inside the training scenarios' forcing range, so a smooth model in a few
forcing predictors interpolates; the shrinkage handles their collinearity (CO2, GMT and aerosols move
together across the three SSPs). Predictors are standardized on the training rows (and cells), the
intercept is per cell and unpenalized, and the ridge strength `lam` is relative to the row count:
    B = (Xc'Xc + lam * R * I)^-1 Xc'Yc   per cell, Xc/Yc centred over the R training rows.

Predictor codes (spec = codes joined by "+", e.g. "g+aer"); every spec contains "g":
  g     Ghat, the fold's emulated global-mean temperature (the current linear pattern)
  g2    Ghat^2 (curvature in the GMT response)
  gslow Ghat memory: 100-year exponential filter of Ghat (slow-ocean / committed-warming state)
  co2   log CO2 (direct CO2 effect beyond warming: stomata, land-sea contrast)
  gaer  global SO2, BC, OM emissions (remote aerosol effects)
  aer   the cell's local SO2, BC, OM, each raw and with a 4-year memory (local aerosol forcing)
  rg    emulated regional temperature: the cell's AR6 region mean tas predicted from forcing by a per-region two-box
        emulator (same design as Ghat), fitted on the training rows only (regional pattern of the forced warming)
Forcing-feature codes (research 2026-12-02, experiments/research/SYNTHESIS.md items 4, 6, 7, 10):
  gfs     Ghat's per-timescale parts as separate columns (fast box = c_fast*EF(F_ghg) + c_afast*EF(SO2), slow box
          likewise; emulate.gmt_parts): slow (deep-ocean) warming may have a different pattern from fast warming
  fpr     fast precipitation term: unfiltered F_ghg (W m-2) and log1p(global BC / historical mean); meant for pr
  aerreg  regional aerosol totals from the FULL-grid maps (incl. ocean): log1p(area-weighted regional mean / its
          1850-2014 mean) for SO2 and BC over E+S Asia (60-150E, 0-50N), Europe+N America (130W-40E, 25-70N), rest
  aerb    transported, saturating SO2 burden: area-weighted Gaussian blur (sigma 1000 km on the sphere) of the full-grid
          SO2(+SO4) emission map at each cell, B/b0 and log1p(B/b0), b0 = 1850-2014 mean over cells;
          aerb500 / aerb1500 = sigma 500 / 1500 km
  hemi    NH/SH SO2 emission asymmetry (NH - SH) / (NH + SH), area-weighted full-grid sums
  ghgsep  CO2 / CH4 / N2O as separate forcing shapes (ln CO2, sqrt CH4, sqrt N2O) so their relative weights are
          fitted on ClimX rather than taken from Myhre 1998
Chemistry codes (experiments/research/chemistry_features.md top 8):
  ods     ozone-hole hinge: eesc = EF(CFC12, 3 y age of air), max(eesc - eesc[1980], 0)
  hfc     non-ozone-depleting halocarbons: CFC11eq - a*EF(CFC12, 3), a by OLS on 1850-1995 (HFC ~ 0)
  ch4     lagged CH4 chemistry (trop. O3, strat. H2O): EF(ln(CH4/722), 4)
  easo2   East-Asia (20-50N, 100-145E) share of the global area-weighted SO2 emission
  so2c    global concave (oxidant-limited) SO2: area-weighted mean of s/(1+s/s*), s = SO2 / historical global mean,
          s* = 95th percentile of s over historical cell-years with s > 0
  ccn     transported kappa-weighted CCN at the cell: ln(1 + N/N0), N = Gaussian blur (1000 km; the note's two-stage
          300 km -> 1500 km kernel collapsed to one isotropic kernel, no rain-out term: full-grid climatological pr is
          not cached) of 0.6*1.0256*SO2*64.07 + 0.1*OM*12.011 (kappa x molar mass), N0 = historical mean over cells
  twg     global Twomey: area-weighted mean over a coarse full grid (every 2nd lat, 4th lon) of ln(1 + N/N0)
  ombc    per-cell SSA proxy ln((OM + eps) / (BC + eps)), eps = 1e-3 x the historical global-mean BC
Codes gfs / aerreg / aerb* / hemi / easo2 / so2c / ccn / twg / ombc need precomputed arrays passed in `aux`
(run_tformer.shift_X builds them).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CODES = ("g", "g2", "gslow", "co2", "gaer", "aer", "rg",
         "gfs", "fpr", "aerreg", "aerb", "aerb500", "aerb1500", "hemi", "ghgsep",
         "ods", "hfc", "ch4", "easo2", "so2c", "ccn", "twg", "ombc")
AUX_CODES = ("gfs", "aerreg", "aerb", "aerb500", "aerb1500", "hemi",
             "easo2", "so2c", "ccn", "twg", "ombc")   # need precomputed `aux` arrays
MAP_CODES = ("aerreg", "aerb", "aerb500", "aerb1500", "hemi", "easo2", "so2c", "ccn", "twg", "ombc")
BURDEN_SIGMA_KM = {"aerb": 1000.0, "aerb500": 500.0, "aerb1500": 1500.0}
EARTH_RADIUS_KM = 6371.0


def _exp_filter(x: np.ndarray, tau: float) -> np.ndarray:
    a = 1.0 / tau
    out = np.empty_like(x, dtype=np.float64)
    acc = x[0]
    for i, v in enumerate(x):
        acc = acc + a * (v - acc)
        out[i] = acc
    return out


def parse_spec(spec: str) -> list[str]:
    codes = spec.split("+")
    bad = [c for c in codes if c not in CODES]
    if bad or "g" not in codes or len(set(codes)) != len(codes):
        raise ValueError(f"bad shift spec {spec!r}: codes must be distinct, from {CODES}, and include 'g'")
    return codes


def raw_predictors(spec: str, ghat: np.ndarray, forc: dict[str, np.ndarray], local: np.ndarray,
                   rg: np.ndarray | None = None, aux: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """(251, C, p) raw predictor values for one scenario series.
    ghat (251,); forc = tformer_data.combined_forcing(...); local = tformer_data.local_tokens(...) (251, C, 6).
    aux: code -> (251, k) global or (251, C, k) per-cell arrays for the AUX_CODES in the spec."""
    n_t, n_c = local.shape[:2]
    cols: list[np.ndarray] = []

    def glob(x: np.ndarray) -> None:
        cols.append(np.broadcast_to(np.asarray(x, np.float64)[:, None], (n_t, n_c)))

    for c in parse_spec(spec):
        if c == "g":
            glob(ghat)
        elif c == "g2":
            glob(ghat ** 2)
        elif c == "gslow":
            glob(_exp_filter(ghat, 100.0))
        elif c == "co2":
            glob(forc["lnCO2"])
        elif c == "gaer":
            for k in ("gSO2", "gBC", "gOM"):
                glob(np.log1p(forc[k] / max(float(np.mean(forc[k][:165])), 1e-30)))
        elif c == "rg":
            if rg is None or rg.shape != (n_t, n_c):
                raise ValueError(f"spec code 'rg' needs the (251, C) emulated regional temperature, got {None if rg is None else rg.shape}")
            cols.append(np.asarray(rg, np.float64))
        elif c == "aer":
            cols += [local[..., j].astype(np.float64) for j in range(local.shape[2])]
        elif c == "fpr":
            glob(forc["F_ghg"])
            glob(np.log1p(forc["gBC"] / max(float(np.mean(forc["gBC"][:165])), 1e-30)))
        elif c == "ghgsep":
            glob(forc["lnCO2"])
            glob(np.sqrt(forc["CH4"]))
            glob(np.sqrt(forc["N2O"]))
        elif c == "ods":
            eesc = _exp_filter(forc["CFC12"], 3.0)
            glob(np.maximum(eesc - eesc[1980 - 1850], 0.0))
        elif c == "hfc":
            glob(hfc_series(forc["CFC11eq"], forc["CFC12"]))
        elif c == "ch4":
            glob(_exp_filter(np.log(forc["CH4"] / 722.0), 4.0))
        elif c in AUX_CODES:
            a = None if aux is None else aux.get(c)
            if a is None or a.shape[0] != n_t or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[1] != n_c):
                raise ValueError(f"spec code {c!r} needs aux[{c!r}] of shape (251, k) or (251, C, k), "
                                 f"got {None if a is None else a.shape}")
            for j in range(a.shape[-1]):
                if a.ndim == 2:
                    glob(a[:, j])
                else:
                    cols.append(np.asarray(a[:, :, j], np.float64))
    return np.stack(cols, axis=2).astype(np.float32)


# ------------------------------------------------------------------ full-grid aerosol features (aerreg, aerb, hemi)
AER_REGIONS = ("easia", "euna", "rest")


def aer_region_masks(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """(nlat, nlon) boolean masks on the full grid; lon in degrees east 0..360. E+S Asia: 60-150E, 0-50N;
    Europe + N America: 130W-40E (230..360 or 0..40), 25-70N; rest = everything else (incl. ocean)."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    easia = (lo >= 60) & (lo <= 150) & (la >= 0) & (la <= 50)
    euna = ((lo >= 230) | (lo <= 40)) & (la >= 25) & (la <= 70) & ~easia
    return {"easia": easia, "euna": euna, "rest": ~(easia | euna)}


def aer_regional(maps: dict[str, np.ndarray], lat: np.ndarray, lon: np.ndarray, n_hist: int = 165) -> np.ndarray:
    """maps: species -> (251, nlat, nlon) full-grid annual emissions of one series (hist + SSP). Returns (251, 6):
    log1p(regional area-weighted mean / its historical mean) for so2 then bc, regions in AER_REGIONS order."""
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    masks = aer_region_masks(lat, lon)
    cols = []
    for sp in ("so2", "bc"):
        for r in AER_REGIONS:
            wr = w * masks[r]
            x = np.einsum("tij,ij->t", maps[sp].astype(np.float64), wr) / wr.sum()
            cols.append(np.log1p(x / max(float(x[:n_hist].mean()), 1e-30)))
    return np.stack(cols, axis=1)


def hemi_asym(so2: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """(251, 1): (NH - SH) / (NH + SH) of the area-weighted SO2 emission totals."""
    w = np.cos(np.deg2rad(lat))
    x = so2.astype(np.float64).sum(axis=2) * w[None]          # (251, nlat)
    nh, sh = x[:, lat > 0].sum(1), x[:, lat < 0].sum(1)
    return ((nh - sh) / np.maximum(nh + sh, 1e-30))[:, None]


def burden_kernel_apply(emis: np.ndarray, lat: np.ndarray, lon: np.ndarray, cell_lat: np.ndarray,
                        cell_lon: np.ndarray, sigma_km: float, chunk: int = 256) -> np.ndarray:
    """Transported-burden proxy at each cell: B(x) = sum_y a_y K(x, y) E(y) / sum_y a_y K(x, y), K = Gaussian in
    great-circle distance (sigma_km), a = cos(lat) cell area. emis (T, nlat, nlon) -> (T, C)."""
    la = np.deg2rad(lat)[:, None] * np.ones((1, len(lon)))
    lo = np.ones((len(lat), 1)) * np.deg2rad(lon)[None]
    la, lo = la.ravel(), lo.ravel()
    area = np.cos(la)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)   # (G, 3)
    E = emis.reshape(emis.shape[0], -1).T.astype(np.float64)                                   # (G, T)
    cl, co = np.deg2rad(cell_lat), np.deg2rad(cell_lon)
    cxyz = np.stack([np.cos(cl) * np.cos(co), np.cos(cl) * np.sin(co), np.sin(cl)], axis=1)   # (C, 3)
    out = np.empty((E.shape[1], len(cl)))
    for c0 in range(0, len(cl), chunk):
        d = EARTH_RADIUS_KM * np.arccos(np.clip(cxyz[c0:c0 + chunk] @ xyz.T, -1.0, 1.0))      # (c, G)
        k = np.exp(-0.5 * (d / sigma_km) ** 2) * area[None]
        k[d > 4 * sigma_km] = 0.0
        out[:, c0:c0 + chunk] = ((k @ E) / k.sum(1, keepdims=True)).T
    return out


def hfc_series(cfc11eq: np.ndarray, cfc12: np.ndarray) -> np.ndarray:
    """CFC11eq - a*EF(CFC12, 3) - b, (a, b) by OLS on 1850-1995 (historical, identical in every series)."""
    e = _exp_filter(cfc12, 3.0)
    n = 1995 - 1850 + 1
    A = np.stack([e[:n], np.ones(n)], axis=1)
    coef, *_ = np.linalg.lstsq(A, cfc11eq[:n], rcond=None)
    return cfc11eq - coef[0] * e - coef[1]


def easo2_share(so2: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(251, 1): East-Asia (20-50N, 100-145E) share of the area-weighted global SO2 emission."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    w = np.cos(np.deg2rad(la))
    ea = (la >= 20) & (la <= 50) & (lo >= 100) & (lo <= 145)
    x = so2.astype(np.float64)
    return (np.einsum("tij,ij->t", x, w * ea) / np.maximum(np.einsum("tij,ij->t", x, w), 1e-30))[:, None]


def so2_concave(so2: np.ndarray, lat: np.ndarray, n_hist: int = 165) -> np.ndarray:
    """(251, 1): area-weighted global mean of s/(1+s/s*), s = SO2 / historical area-weighted global mean,
    s* = 95th percentile of s over historical cell-years with s > 0."""
    w = np.cos(np.deg2rad(lat))[None, :, None] * np.ones((1, 1, so2.shape[2]))
    x = so2.astype(np.float64)
    ebar = float((x[:n_hist] * w).sum() / (w.sum() * n_hist))
    s = x / max(ebar, 1e-30)
    hs = s[:n_hist]
    s_star = float(np.percentile(hs[hs > 0], 95))
    return (((s / (1 + s / s_star)) * w).sum(axis=(1, 2)) / w.sum())[:, None]


def ccn_source(so2: np.ndarray, om: np.ndarray) -> np.ndarray:
    """kappa x molar-mass weighted CCN source (arbitrary units): 0.6*1.0256*SO2*64.07 + 0.1*OM*12.011."""
    return 0.6 * 1.0256 * so2.astype(np.float64) * 64.07 + 0.1 * om.astype(np.float64) * 12.011


def burden_features(B: np.ndarray, b0: float) -> np.ndarray:
    """(T, C) burden -> (T, C, 2): B/b0 (aerosol-radiation, linear) and log1p(B/b0) (aerosol-cloud, saturating)."""
    r = B / max(b0, 1e-30)
    return np.stack([r, np.log1p(r)], axis=2)


def standardization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(xm, xs), each (1, 1, p), over rows and cells."""
    return X.mean(axis=(0, 1), keepdims=True), np.maximum(X.std(axis=(0, 1), keepdims=True), 1e-6)


@dataclass
class Ridge:
    xm: np.ndarray      # (1, 1, p) predictor standardization mean (training rows x cells)
    xs: np.ndarray      # (1, 1, p)
    A: np.ndarray       # (E, C)
    B: np.ndarray       # (C, p, E)
    lam: float

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray, lam: float,
            scale: tuple[np.ndarray, np.ndarray] | None = None, w: np.ndarray | None = None) -> "Ridge":
        """X (R, C, p) raw predictors; Y (R, E, C) targets (model-space quantiles, E = 12*4*L).
        scale: fixed (xm, xs) predictor standardization (e.g. from the global cell set, so the penalty means the
        same thing when a submission is fitted band by band); default = this X's own.
        w: optional (R,) row weights (importance weights for covariate shift), rescaled to mean 1."""
        if X.shape[0] != Y.shape[0] or X.shape[1] != Y.shape[2]:
            raise ValueError(f"shape mismatch X {X.shape} Y {Y.shape}")
        if scale is None:
            scale = standardization(X)
        xm, xs = scale
        Z = (X - xm) / xs
        n_r, _, p = Z.shape
        w = np.ones(n_r) if w is None else np.asarray(w, np.float64) / np.mean(w)
        zc_m = np.einsum("r,rcp->cp", w, Z) / n_r                # (C, p) weighted per-cell mean
        y_m = np.einsum("r,rec->ec", w, Y) / n_r                 # (E, C)
        sw = np.sqrt(w).astype(np.float32)[None, None, :]
        Zt = np.ascontiguousarray((Z - zc_m[None]).transpose(1, 2, 0), dtype=np.float32) * sw   # (C, p, R)
        ztz = np.matmul(Zt.astype(np.float64), Zt.transpose(0, 2, 1).astype(np.float64))
        # Ghat (column 0) is unpenalized: shrinking it would weaken the warming response, the wrong
        # direction under extrapolation; only the added predictors are shrunk toward 0. Floor 1e-6: cells whose
        # local emissions are constant (e.g. zero) have an all-zero centred column.
        pen = np.full(p, max(lam, 1e-6))
        pen[0] = 1e-6
        ztz += n_r * np.diag(pen)[None]
        Yt = np.ascontiguousarray(Y.transpose(2, 0, 1), dtype=np.float32)                 # (C, R, E)
        zty = np.matmul(Zt, (Yt - y_m.T[:, None, :]) * sw[0, 0][None, :, None]).astype(np.float64)  # (C, p, E)
        B = np.linalg.solve(ztz, zty)                            # (C, p, E)
        A = y_m - np.einsum("cp,cpe->ec", zc_m, B)
        return cls(xm, xs, A.astype(np.float32), B.astype(np.float32), lam)

    @classmethod
    def fit_path(cls, X: np.ndarray, Y: np.ndarray, lams, scale: tuple[np.ndarray, np.ndarray] | None = None
                 ) -> list["Ridge"]:
        """Ridge.fit (unweighted) for several lam at once: the centred cross-products are computed once and only the
        (C, p, p) solve repeats per lam. Same estimator as Ridge.fit(X, Y, lam, scale) for every lam."""
        if X.shape[0] != Y.shape[0] or X.shape[1] != Y.shape[2]:
            raise ValueError(f"shape mismatch X {X.shape} Y {Y.shape}")
        if scale is None:
            scale = standardization(X)
        xm, xs = scale
        Z = (X - xm) / xs
        n_r, _, p = Z.shape
        zc_m = Z.mean(axis=0).astype(np.float64)                 # (C, p)
        y_m = Y.mean(axis=0, dtype=np.float64)                    # (E, C)
        Zt = np.ascontiguousarray((Z - zc_m[None]).transpose(1, 2, 0), dtype=np.float32)   # (C, p, R)
        ztz0 = np.matmul(Zt.astype(np.float64), Zt.transpose(0, 2, 1).astype(np.float64))
        zty = np.matmul(Zt, np.ascontiguousarray(Y.transpose(2, 0, 1), dtype=np.float32)).astype(np.float64)
        zty -= Zt.sum(axis=2, dtype=np.float64)[:, :, None] * y_m.T[:, None, :]    # centre Y without a full copy
        out = []
        for lam in lams:
            pen = np.full(p, max(lam, 1e-6))
            pen[0] = 1e-6
            B = np.linalg.solve(ztz0 + n_r * np.diag(pen)[None], zty)
            A = y_m - np.einsum("cp,cpe->ec", zc_m, B)
            out.append(cls(xm, xs, A.astype(np.float32), B.astype(np.float32), lam))
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X (T, C, p) raw -> (T, E, C)."""
        Z = np.ascontiguousarray(((X - self.xm) / self.xs).transpose(1, 0, 2), dtype=np.float32)  # (C, T, p)
        return self.A[None] + np.matmul(Z, self.B).transpose(1, 2, 0)


def weighted_err(pred: np.ndarray, truth: np.ndarray, sd: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per-element-group mean squared standardized error. pred/truth (T, E, C); sd (E, C); w (C,) cell
    weights (region-balanced, as the metric). Returns (E,) means over years and weighted cells."""
    z = ((pred - truth) / sd[None]) ** 2
    return np.einsum("tec,c->e", z, w) / (z.shape[0] * w.sum())


# ------------------------------------------------------------------ covariate shift: density ratio
def global_features(ghat: np.ndarray, forc: dict[str, np.ndarray]) -> np.ndarray:
    """(251, 6) forcing-space description of each year for the domain classifier: Ghat, its 10-y rate,
    log CO2, and global SO2 / BC / OM (log1p of the ratio to the historical mean)."""
    rate = np.zeros_like(ghat)
    rate[10:] = (ghat[10:] - ghat[:-10]) / 10.0
    rate[:10] = rate[10]
    cols = [ghat, rate, forc["lnCO2"]]
    for k in ("gSO2", "gBC", "gOM"):
        cols.append(np.log1p(forc[k] / max(float(np.mean(forc[k][:165])), 1e-30)))
    return np.stack(cols, axis=1)


def logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    """L2-penalized logistic regression by Newton's method; X already standardized. Returns (p + 1,) with the
    intercept first (unpenalized)."""
    A = np.concatenate([np.ones((len(X), 1)), X], axis=1)
    b = np.zeros(A.shape[1])
    pen = np.full(A.shape[1], l2)
    pen[0] = 0.0
    for _ in range(iters):
        q = 1.0 / (1.0 + np.exp(-A @ b))
        g = A.T @ (q - y) + pen * b
        H = (A * (q * (1 - q))[:, None]).T @ A + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC."""
    r = np.argsort(np.argsort(score)) + 1.0
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def density_ratio(x_train: np.ndarray, x_test: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, dict]:
    """Probabilistic-classification density ratio (Bickel, Brueckner & Scheffer 2007):
    w(x) = p_test(x) / p_train(x) = [P(test|x) / P(train|x)] * (n_train / n_test), at the training rows.
    Also returns adversarial-validation diagnostics: in-sample AUC and a 5-block (contiguous years) CV AUC."""
    X = np.concatenate([x_train, x_test])
    y = np.r_[np.zeros(len(x_train)), np.ones(len(x_test))]
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-9)
    Z = (X - mu) / sd
    b = logistic_fit(Z, y, l2)
    logit = b[0] + Z @ b[1:]
    w = np.exp(logit[:len(x_train)]) * (len(x_train) / len(x_test))
    folds = np.r_[np.arange(len(x_train)) * 5 // len(x_train), np.arange(len(x_test)) * 5 // len(x_test)]
    cv = np.empty(len(y))
    for f in range(5):
        tr = folds != f
        bf = logistic_fit(Z[tr], y[tr], l2)
        cv[~tr] = bf[0] + Z[~tr] @ bf[1:]
    return w, {"auc": auc(logit, y), "auc_cv": auc(cv, y), "coef": b.tolist()}


def temper(w: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Flattened weights w**alpha (Shimodaira 2000), mean 1, and their effective sample size (sum w)^2 / sum w^2."""
    v = np.asarray(w, np.float64) ** alpha
    v = v / v.mean()
    return v, float(v.sum() ** 2 / (v ** 2).sum())

