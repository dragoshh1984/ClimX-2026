"""Full-resolution SSP2-4.5 submission for the `analog` pipeline, and the field-level hybrid built from it.

analog deployment: run_analog.forcing_state(fold='ssp245', train = all three SSPs + historical), then per band of 12
latitude rows the same per-cell fits, donor-pool centring and rendering as the LOSO eval (run_analog.fit_render) on the
band's full-res land cells. Indices per realization, unweighted mean over the args.k realizations of this one emulator.
Ocean cells (never scored) are copied from pangolin's submission bands, as in tformer_submit.py.

Hybrid (`--hybrid-temp <submit dir>`): ONE emulator whose temperature fields (tas, tasmax, tasmin) come from the given
qdm submission and whose pr field comes from analog. Every ClimX index is a function of a single variable group
(temperature indices of tas/tasmax/tasmin, pr indices of pr), so the hybrid's indices are exactly the temperature
columns of the qdm file and the pr columns of the analog file. This is a field-level combination (CLAUDE.md rule 4
allows it); no weights, no per-index choice inside a variable group.

Usage:
  uv run python scripts/analog_submit.py --gmt twobox-sm21 [--bands 0-15] [--workers 14]
  uv run python scripts/analog_submit.py --gmt twobox-sm21 --assemble-only [--hybrid-temp <qdm submit dir name>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import full_submit as FS  # noqa: E402
import run_analog as RA  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import analog as A  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER, base_thresholds  # noqa: E402
from climx.members import ALL_VARS  # noqa: E402

N_HIST = R.N_HIST
SUBMIT_ROOT = Path("outputs/tformer/submit")
PANGOLIN_DIR = Path("outputs/roggi/full/pangolin_s0_n243")
PR_INDICES = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
TEMP_INDICES = tuple(k for k in INDEX_ORDER if k not in PR_INDICES)


def run_band(band: int, args: argparse.Namespace, S: dict, cal: dict) -> dict[str, np.ndarray]:
    t0 = time.time()
    rows = np.arange(band * 12, band * 12 + 12)
    land = np.flatnonzero(MF.MASK[rows].ravel() >= 0)       # column positions within the band
    series, hist_flat, hcal = FS.band_inputs(args.full_cache, cal, band)
    thr = {k: v[:, land] for k, v in base_thresholds(hist_flat, hcal["year"], hcal["doy"]).items()}
    del hist_flat
    daily = {"hist": {v: np.ascontiguousarray(series[R.SSPS[0]][v][:N_HIST][..., land]) for v in ALL_VARS}}
    for s in R.SSPS:
        daily[s] = {v: np.ascontiguousarray(series[s][v][N_HIST:][..., land]) for v in ALL_VARS}
    del series
    stats = {k: A.year_stats(d) for k, d in daily.items()}
    RT.log(f"band {band:02d}: {len(land)} land cells, inputs + stats ({time.time() - t0:.0f}s)")
    land_pred, _ = RA.fit_render(args, S, stats, daily, thr, len(land), t0)
    base = np.load(PANGOLIN_DIR / f"band_{band:02d}.npz")
    out = {k: base[k].astype(np.float32).copy() for k in INDEX_ORDER}
    for k in INDEX_ORDER:
        out[k][:, land] = land_pred[k]
    return out


def assemble(out_dir: Path, name: str):
    import pandas as pd
    missing = [b for b in range(FS.N_BANDS) if not (out_dir / f"band_{b:02d}.npz").exists()]
    if missing:
        RT.log(f"bands still missing: {missing}; not assembling")
        return None
    bands = [np.load(out_dir / f"band_{b:02d}.npz") for b in range(FS.N_BANDS)]
    cols = {k: np.concatenate([b[k] for b in bands], axis=1).astype(np.float64).ravel() for k in FS.SUB_COLUMNS}
    n_rows = 86 * FS.N_LAT * FS.N_LON
    df = pd.DataFrame({"row_id": np.arange(n_rows, dtype=np.int64), **cols})
    check(df, n_rows)
    path = out_dir / f"submission_{name}.parquet"
    df.to_parquet(path, index=False)
    RT.log(f"wrote {path} rows={len(df)}")
    return df


def check(df, n_rows: int) -> None:
    if len(df) != n_rows or not np.array_equal(df["row_id"].to_numpy(), np.arange(n_rows)):
        raise ValueError("submission has wrong length or row order")
    if not np.isfinite(df[list(FS.SUB_COLUMNS)].to_numpy()).all():
        raise ValueError("submission has non-finite values")
    if not (240 < df["TXx"].mean() < 320 and 200 < df["TNn"].mean() < 300):
        raise ValueError("TXx/TNn not in Kelvin")


def hybrid(analog_df, temp_dir: str, analog_name: str) -> None:
    import pandas as pd
    tdir = SUBMIT_ROOT / temp_dir
    tdf = pd.read_parquet(tdir / f"submission_{temp_dir}.parquet")
    n_rows = 86 * FS.N_LAT * FS.N_LON
    check(tdf, n_rows)
    out = tdf.copy()
    for k in PR_INDICES:
        out[k] = analog_df[k].to_numpy()
    check(out, n_rows)
    name = f"hybrid_T-{temp_dir}_P-{analog_name}"
    hdir = SUBMIT_ROOT / f"hybrid_P-{analog_name}"
    hdir.mkdir(parents=True, exist_ok=True)
    path = hdir / f"submission_{name}.parquet"
    out.to_parquet(path, index=False)
    (hdir / "sources.json").write_text(json.dumps(
        {"temperature_fields": temp_dir, "pr_field": analog_name,
         "temperature_columns": list(TEMP_INDICES), "pr_columns": list(PR_INDICES)}, indent=1))
    for k in FS.SUB_COLUMNS:
        a, b = out[k].to_numpy(), tdf[k].to_numpy()
        RT.log(f"  {k:7s} mean {a.mean():9.3f} (temp source {b.mean():9.3f})  corr {np.corrcoef(a, b)[0, 1]:.4f}")
    RT.log(f"wrote {path} rows={len(out)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    RA.add_args(ap)
    ap.add_argument("--bands", default="0-15")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--hybrid-temp", default=None, help="qdm submit dir supplying the temperature fields")
    args = ap.parse_args()
    args.gmt_taus = tuple(args.gmt_taus)
    if args.smoke:
        raise NotImplementedError("--smoke is not supported in the submission path")
    RT.CAL364 = True
    name = RA.run_name(args)
    out_dir = SUBMIT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.assemble_only:
        S = RA.forcing_state(args, R.TEST, list(R.SSPS))
        cal = json.loads((args.full_cache / "calendar.json").read_text())
        for band in FS.parse_bands(args.bands):
            f = out_dir / f"band_{band:02d}.npz"
            if f.exists():
                continue
            t0 = time.time()
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **run_band(band, args, S, cal))
            tmp.rename(f)
            RT.log(f"band {band:02d} done in {time.time() - t0:.0f}s")
    df = assemble(out_dir, name)
    if df is not None and args.hybrid_temp:
        hybrid(df, args.hybrid_temp, name)


if __name__ == "__main__":
    main()
