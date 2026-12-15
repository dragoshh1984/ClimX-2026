"""`seqgen`: forcing-conditioned semi-Markov precipitation generator built from real days (per cell).

Every realization is a fresh daily sequence, synthesized one day at a time. The next day is a real bank day (cell's own
history: historical years + the fold's training SSPs) whose PREDECESSOR is in the same state as today's simulated day:
  state = dry with run length in DRY_BINS, or wet with run length in WET_BINS x amount class (below / above the cell's
          wet-day median),
  restricted to a 15-day day-of-year bin (target day jittered by +-7 days so bin edges do not show), and optionally to
  bank years of the same wet-year regime (tercile of the cell's annual wet-day count, the regime itself drawn per
  realization-year from a kernel-drawn bank year), so wet and dry years keep their own spell populations.
The successor is accepted with probability proportional to the analog arm's donor-year kernel (Laplace in forced GMT
over the K nearest bank years), optionally times a forced tilt of the wet/dry transition: logit p shifted by
beta * (G_target - G_bank_year), beta per AR6 region x season x yesterday wet/dry, fitted on training rows only.
So spell lengths, wet/dry persistence and their response to forcing come from the bank's real transitions near the
target's forcing (and from the tilt beyond it), not from copying whole donor years.

Amounts are the successor days' real amounts, moved to the target forcing by the analog arm's multiplicative
quantile map (8 levels per cell-month, linear in GMT + SO2 term) applied to wet days only; wet days stay >= 1 mm, so
the occurrence sequence is the generator's own. Output: daily pr fields (indices are computed by the caller).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .members import MONTH_OF_DOY

WET_THR = 1.0
# dry run length -> bin: 1, 2, 3, 4-5, 6-8, 9-13, 14-21, 22-34, 35-55, 56-89, 90+
DRY_EDGES = np.array([1, 2, 3, 4, 6, 9, 14, 22, 35, 56, 90])
N_DRY = len(DRY_EDGES)
N_WETRUN = 4                                    # wet run length 1, 2, 3, 4+
N_STATE = N_DRY + 2 * N_WETRUN
DOY_BIN = 15
N_DBIN = int(np.ceil(365 / DOY_BIN))            # 25 (last bin 5 days)
MAX_RUN = 400
DRY_BIN_OF_RUN = np.searchsorted(DRY_EDGES, np.arange(MAX_RUN + 1), side="right") - 1   # run 0 unused
SEASON_OF_DOY = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])[MONTH_OF_DOY]          # DJF MAM JJA SON


def state_of(wet: np.ndarray, run: np.ndarray, heavy: np.ndarray) -> np.ndarray:
    """State index after a day: dry -> dry-run bin; wet -> N_DRY + 2 * wet-run bin + heavy."""
    r = np.minimum(run, MAX_RUN)
    return np.where(wet, N_DRY + 2 * (np.minimum(r, N_WETRUN) - 1) + heavy, DRY_BIN_OF_RUN[r]).astype(np.int32)


@dataclass
class Bank:
    """Real days of one cell chunk. NB bank days (segments concatenated), cc cells."""
    pr: np.ndarray          # (NB, cc) float32 mm/day
    flag: np.ndarray        # (NB, cc) uint8: bit0 wet, bit1 heavy (amount above the cell's wet-day median)
    year: np.ndarray        # (NB,) int32 bank-year id
    doy: np.ndarray         # (NB,) int16 0..364
    valid: np.ndarray       # (NB,) bool: has a predecessor in the same segment and is not a padded calendar day
    regime: np.ndarray      # (NBY, cc) int8 wet-year tercile of each bank year per cell


def build_bank(segments: list[np.ndarray], seg_year0: list[int], pad_last: list[bool]) -> Bank:
    """segments: list of (Y_s, 365, cc) float32 pr arrays (consecutive years of one run); bank-year ids are
    seg_year0[s] + y. pad_last[s]: the segment's last year has a padded 365th day (2014 / 2100 calendars)."""
    prs, years, doys, valids = [], [], [], []
    for x, y0, pad in zip(segments, seg_year0, pad_last):
        Y = x.shape[0]
        prs.append(x.reshape(Y * 365, -1))
        years.append(np.repeat(np.arange(y0, y0 + Y), 365))
        doys.append(np.tile(np.arange(365), Y))
        v = np.ones(Y * 365, bool)
        v[0] = False                                         # no predecessor
        if pad:
            v[-1] = False                                    # padded 365th day
        valids.append(v)
    pr = np.ascontiguousarray(np.concatenate(prs).astype(np.float32))
    year = np.concatenate(years).astype(np.int32)
    wet = pr >= WET_THR
    med = np.array([np.median(pr[wet[:, c], c]) if wet[:, c].any() else WET_THR for c in range(pr.shape[1])],
                   np.float32)
    heavy = wet & (pr > med[None])
    nby = int(year.max()) + 1
    nwet = np.zeros((nby, pr.shape[1]))
    np.add.at(nwet, year, wet)
    present = np.zeros(nby, bool)
    present[np.unique(year)] = True
    regime = np.zeros((nby, pr.shape[1]), np.int8)
    q = np.quantile(nwet[present], [1 / 3, 2 / 3], axis=0)                  # (2, cc)
    regime[present] = (nwet[present] > q[0]).astype(np.int8) + (nwet[present] > q[1])
    return Bank(pr, (wet.astype(np.uint8) | (heavy.astype(np.uint8) << 1)), year,
                np.concatenate(doys).astype(np.int16), np.concatenate(valids), regime)


@dataclass
class Table:
    """Bank days sorted by key per cell: order (NB, cc) bank-day index; off / cnt (n_keys, cc)."""
    order: np.ndarray
    off: np.ndarray
    cnt: np.ndarray
    n_keys: int


def _table(key: np.ndarray, n_keys: int) -> Table:
    """key (NB, cc) int32 with -1 = not a candidate."""
    NB, cc = key.shape
    k = np.where(key < 0, n_keys, key)
    order = np.argsort(k, axis=0, kind="stable").astype(np.int32)
    cnt = np.zeros((n_keys + 1, cc), np.int32)
    np.add.at(cnt, (k, np.broadcast_to(np.arange(cc), k.shape)), 1)
    off = np.zeros((n_keys + 1, cc), np.int64)
    off[1:] = np.cumsum(cnt[:-1], axis=0)
    return Table(order, off[:n_keys], cnt[:n_keys], n_keys)


def pre_state(b: Bank, seg_start: np.ndarray) -> np.ndarray:
    """(NB, cc) state of each bank day's predecessor, -1 where invalid. seg_start (NB,) bool marks segment starts.
    Run lengths are counted inside segments (a run never crosses a segment start)."""
    NB, cc = b.pr.shape
    wet = (b.flag & 1).astype(bool)
    heavy = (b.flag >> 1).astype(np.int32)
    run = np.zeros((NB, cc), np.int32)
    cur = np.zeros(cc, np.int32)
    for e in range(NB):
        if seg_start[e]:
            cur[:] = 1
        else:
            cur = np.where(wet[e] == wet[e - 1], cur + 1, 1)
        run[e] = cur
    out = np.full((NB, cc), -1, np.int32)
    ok = b.valid.copy()
    ok[0] = False
    e = np.flatnonzero(ok)
    out[e] = state_of(wet[e - 1], run[e - 1], heavy[e - 1])
    return out


def build_tables(b: Bank, pst: np.ndarray, use_regime: bool) -> tuple[Table, Table | None, np.ndarray]:
    """Pooled table keyed by (state, doy bin); optional regime table keyed by (regime, state, doy bin); fallback map
    fb (n_keys, cc) from each pooled key to the nearest non-empty key (shorter run, then other amount class, then
    neighbouring doy bins)."""
    dbin = (b.doy // DOY_BIN).astype(np.int32)
    kp = np.where(pst >= 0, pst * N_DBIN + dbin[:, None], -1)
    nk = N_STATE * N_DBIN
    tp = _table(kp, nk)
    tr = None
    if use_regime:
        reg = b.regime[b.year].astype(np.int32)                             # (NB, cc)
        kr = np.where(pst >= 0, reg * nk + kp, -1)
        tr = _table(kr, 3 * nk)
    cc = pst.shape[1]
    fb = np.tile(np.arange(nk, dtype=np.int32)[:, None], (1, cc))
    have = tp.cnt > 0
    ok = have.copy()
    for d in range(N_DBIN):
        # dry: shorter dry run (lower bin) first
        for s in range(1, N_DRY):
            k, k0 = s * N_DBIN + d, (s - 1) * N_DBIN + d
            m = ~ok[k] & ok[k0]
            fb[k, m], ok[k, m] = fb[k0, m], True
        # wet: shorter wet run with the same amount class, then the other amount class
        for h in (0, 1):
            for w in range(1, N_WETRUN):
                k = (N_DRY + 2 * w + h) * N_DBIN + d
                k0 = (N_DRY + 2 * (w - 1) + h) * N_DBIN + d
                m = ~ok[k] & ok[k0]
                fb[k, m], ok[k, m] = fb[k0, m], True
        for w in range(N_WETRUN):
            for h in (0, 1):
                k = (N_DRY + 2 * w + h) * N_DBIN + d
                k0 = (N_DRY + 2 * w + 1 - h) * N_DBIN + d
                m = ~ok[k] & ok[k0]
                fb[k, m], ok[k, m] = fb[k0, m], True
    # neighbouring doy bins, widening
    for dist in range(1, N_DBIN):
        if ok.all():
            break
        for s in range(N_STATE):
            for d in range(N_DBIN):
                k = s * N_DBIN + d
                for d2 in ((d - dist) % N_DBIN, (d + dist) % N_DBIN):
                    k2 = s * N_DBIN + d2
                    m = ~ok[k] & ok[k2]
                    fb[k, m], ok[k, m] = fb[k2, m], True
    # still empty (a cell with no transitions of that kind at all): dry-run-1 key of the same bin, else any key
    for k in range(nk):
        m = ~ok[k]
        if m.any():
            d = k % N_DBIN
            alt = fb[d]                                                     # state 0 (dry run 1)
            fb[k, m] = alt[m]
    return tp, tr, fb


def logit_tilt_fit(n_prev: np.ndarray, n_wet: np.ndarray, g: np.ndarray, iters: int = 25) -> np.ndarray:
    """Binomial logistic slope of P(wet today | yesterday's class) on g, from per-row counts.
    n_prev, n_wet (N, G) per row and group; g (N,). Returns slope (G,) per unit g (IRLS, 2 parameters per group)."""
    a = np.log(np.maximum(n_wet.sum(0), 1) / np.maximum(n_prev.sum(0) - n_wet.sum(0), 1))
    b = np.zeros(n_prev.shape[1])
    gc = g - g.mean()
    for _ in range(iters):
        eta = a[None] + b[None] * gc[:, None]
        p = 1 / (1 + np.exp(-eta))
        w = n_prev * p * (1 - p)
        r = n_wet - n_prev * p
        h00, h01, h11 = w.sum(0), (w * gc[:, None]).sum(0), (w * gc[:, None] ** 2).sum(0)
        g0, g1 = r.sum(0), (r * gc[:, None]).sum(0)
        det = np.maximum(h00 * h11 - h01 ** 2, 1e-12)
        a = a + (h11 * g0 - h01 * g1) / det
        b = b + (h00 * g1 - h01 * g0) / det
    return b


@dataclass
class SimSpec:
    """Per-fold, cell-chunk-independent inputs of the simulation."""
    n_real: int
    kernel: np.ndarray          # (T, NBY) donor-year acceptance weights per target year, max 1 per row (0 = never)
    kcdf: np.ndarray            # (T, NBY) cumulative kernel distribution (regime donor draw)
    max_tries: int
    use_regime: bool
    g_bank: np.ndarray          # (NBY,) forced GMT of each bank year
    g_target: np.ndarray        # (T,) forced GMT of each target year
    strat: bool = False         # regime donor draw stratified across the R realizations of a cell-year
    p_cont: float = 0.0         # probability of continuing with the real next bank day when its bank state matches
    anchor_share: np.ndarray | None = None   # (T,) share of realizations following a training SSP's real sequence
    anchor_start: np.ndarray | None = None   # bank-day indices of 1 Jan 2015 of the training SSPs
    month_donor: bool = False     # `mon`: each month a lane follows one real month of a kernel-drawn donor year
    month_tries: int = 8          # donor-year draws per month start (state must match the lane), else ordinary jumps
    block_months: int = 0         # `blk<n>`: whole real blocks of n months (1 / 3 / 12) from kernel donor years, landed
                                  # without a state match (sequence and amounts of the block kept together)
    mem_spell: float = 1.0        # `q<r>` (with m<s>): weight factor of candidates whose landing-day pre-state != lane's
    mem_sigma: float = 0.0        # `m<s>` (blk only): season-memory Gaussian width (state sd units), 0 = off
    mem_anom: np.ndarray | None = None   # (NBY, n_blocks, NREG, 2) forced-anomaly state of each bank year's blocks
    mem_prev: np.ndarray | None = None   # (NBY, n_blocks, NREG, 2) anomaly of the block PRECEDING block b in year y's
                                         # own timeline (block b-1, or block n-1 of year y-1; NaN if not in the bank)
    perm_rho: float = 0.0         # `r<rho>` (blk only): rank-copula reassignment of the cell's drawn donor blocks to its
                                  # lanes, AR(1) rho on the lane's block-total rank (donor multiset unchanged)
    block_defer: bool = False     # `dw` (blk only): switch each lane to its new donor at the end of its dry spell
    block_shift: int = 0          # `s<k>` (blk only): landing day shifted by up to k days to match the lane's state
    strat_latin: bool = False     # `sdl` (blk only): Latin square of donor strata over the lanes x blocks of a year
    strat_donor: bool = False     # `sd`: mon / blk donor-year draws stratified across the R lanes of each cell
                                  # (systematic sample of the kernel CDF in random lane order, fresh per block start)
    anchor_follow: bool = False   # `f`: anchored lanes take the real next bank day without the state match
    anchor_month: np.ndarray | None = None   # (12,) `ancv10` month splice: extra share of the NOT annually anchored
                                             # lanes that follow the same-year real sequence through month m of 2015
    tilt_mode: str = "logit"    # 'logit': beta = logit slope /K; 'add': beta = additive P(wet) slope /K (frequency-neutral
                                # persistence tilt built by the caller)
    tilt_cont: bool = False     # apply the tilt at block continuations too (accept with ratio / rmax, else jump)


def tilted_p(f: np.ndarray, beta_v: np.ndarray, dg: np.ndarray, mode: str) -> np.ndarray:
    """Target P(wet) from the bank key's wet share f, the forced slope beta_v and the GMT gap dg = G_target - G_bank."""
    if mode == "logit":
        return 1 / (1 + np.exp(-(np.log(f / (1 - f)) + beta_v * dg)))
    if mode == "add":
        return np.clip(f + beta_v * dg, 1e-3, 1 - 1e-3)
    raise ValueError(mode)


def tilt_accept(f: np.ndarray, pt: np.ndarray, is_wet: np.ndarray) -> np.ndarray:
    """Acceptance probability ratio / rmax that turns draws with P(wet) = f into draws with P(wet) = pt."""
    ratio = np.where(is_wet, pt / f, (1 - pt) / (1 - f))
    return ratio / np.maximum(pt / f, (1 - pt) / (1 - f))


def successor_wet_fraction(b: Bank, tp: Table) -> np.ndarray:
    """(n_keys, cc) share of wet days among each pooled key's candidate successors (0.5 where empty)."""
    NB, cc = b.pr.shape
    wet = (b.flag & 1).astype(np.float64)
    out = np.full((tp.n_keys, cc), 0.5)
    for c in range(cc):
        o = tp.order[:, c]
        cs = np.concatenate([[0.0], np.cumsum(wet[o, c])])
        n = tp.cnt[:, c]
        st = tp.off[:, c]
        m = n > 0
        out[m, c] = (cs[st[m] + n[m]] - cs[st[m]]) / n[m]
    return out


DEFER_CAP = 62      # `dw`: max days a lane waits past the block start before a forced switch
DEFER_SHIFT = 15    # `dw`: landing searches the new donor year within +-15 days for a wet day


def lane_u(rng: np.random.Generator, cc: int, R: int, strat: bool) -> np.ndarray:
    """(cc * R,) uniforms for a donor draw per lane; strat: a systematic sample over the R lanes of each cell
    (one point per 1/R stratum, random offset, random lane order), so the lanes cover the kernel CDF evenly."""
    if not strat:
        return rng.random(cc * R)
    return ((np.argsort(rng.random((cc, R)), axis=1) + rng.random((cc, 1))) / R).ravel()


def perm_reassign(rng: np.random.Generator, b: Bank, ystart: np.ndarray, y: np.ndarray, todo: np.ndarray,
                  cell: np.ndarray, d: int, spec: SimSpec, carry: dict, L: int) -> np.ndarray:
    """`r<rho>`: the donor years drawn for one cell's lanes at a block start are kept as a set and handed out again:
    donors sorted by their real block total at that cell, lanes sorted by rho * z_lane + sqrt(1 - rho^2) * eps (z_lane
    = normal score of the lane's previous block-total rank in its cell), k-th lane gets the k-th donor. The donor
    multiset per cell is unchanged, so anything local to one block keeps its ensemble distribution exactly; only the
    lane-wise sequence (season-to-season rank correlation ~ rho) changes. Returns the reassigned years for todo."""
    from scipy.special import ndtri
    NB = b.pr.shape[0]
    bm = spec.block_months
    nd = int((MONTH_OF_DOY[d:365] // bm == MONTH_OF_DOY[d] // bm).sum())
    rows = np.minimum(ystart[y][:, None] + d + np.arange(nd)[None], NB - 1)             # (n, nd)
    ct = cell[todo]
    tot = b.pr[rows, ct[:, None]].sum(1).astype(np.float64) + 1e-6 * rng.random(todo.size)   # random tie-break
    if "perm_z" not in carry:
        carry["perm_z"] = np.zeros(L)
        carry["perm_has"] = np.zeros(L, bool)
    z = carry["perm_z"][todo]
    has = carry["perm_has"][todo]
    rho = spec.perm_rho
    sc = np.where(has, rho * z + np.sqrt(1 - rho * rho) * rng.standard_normal(todo.size), rng.standard_normal(todo.size))
    o_t = np.lexsort((tot, ct))                       # donors, grouped by cell (ascending), by total within cell
    o_s = np.lexsort((sc, ct))                        # lanes, grouped by cell, by score within cell
    y_new = np.empty_like(y)
    y_new[o_s] = y[o_t]
    cnt = np.bincount(ct, minlength=int(ct.max()) + 1)
    g0 = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    pos = np.arange(todo.size) - g0[ct[o_s]]           # rank of the donor each lane received, within its cell
    zz = np.empty(todo.size)
    zz[o_s] = ndtri((pos + 0.5) / cnt[ct[o_s]])
    carry["perm_z"][todo] = zz
    carry["perm_has"][todo] = True
    return y_new


def simulate_year(rng: np.random.Generator, b: Bank, tp: Table, tr: Table | None, fb: np.ndarray, spec: SimSpec,
                  t: int, carry: dict, beta: np.ndarray | None = None, fwet_key: np.ndarray | None = None,
                  pst: np.ndarray | None = None, n_days: int = 365) -> np.ndarray:
    """One target year for all lanes (cc cells x R realizations, lane = cell * R + r). carry holds the lane state
    across years ('wet', 'run', 'heavy'; empty dict at the first year = start dry, run 1).
    beta (4 seasons, 2 yesterday dry/wet, cc): forced logit slope per unit GMT of P(wet today); with fwet_key (the
    pooled key's successor wet share) it tilts acceptance so P(wet) moves by beta * (G_target - G_bank_year).
    pst (NB, cc) bank pre-states: with spec.p_cont > 0, a lane continues with the real next bank day (prev + 1) with
    probability p_cont when that day's bank pre-state equals the simulated state (real blocks between
    state-matched jumps; the jump draws carry the kernel / tilt acceptance).
    Returns the bank-day index chosen for each day (n_days, lanes) int32."""
    cc = b.pr.shape[1]
    R = spec.n_real
    L = cc * R
    cell = np.repeat(np.arange(cc, dtype=np.int64), R)
    first = "wet" not in carry
    if first:
        carry.update(wet=np.zeros(L, bool), run=np.ones(L, np.int32), heavy=np.zeros(L, np.int32),
                     prev=np.full(L, -1, np.int64), u_anc=rng.random(L), u_mon=rng.random(L))
    # shared-start anchor: lanes with u_anc < share[t] follow a training SSP's real sequence from 1 Jan 2015
    anc = (carry["u_anc"] < spec.anchor_share[t]) if spec.anchor_share is not None else np.zeros(L, bool)
    wet, run, heavy = carry["wet"], carry["run"], carry["heavy"]
    kw = spec.kernel[t]
    reg = None
    if spec.use_regime:
        if spec.strat:   # systematic sample over the realizations of each cell, in random order
            u = (np.argsort(rng.random((cc, R)), axis=1) + rng.random((cc, 1))).ravel() / R
        else:
            u = rng.random(L)
        y0 = np.searchsorted(spec.kcdf[t], u * spec.kcdf[t, -1], side="right")
        reg = b.regime[np.minimum(y0, b.regime.shape[0] - 1), cell].astype(np.int64)
    nk = N_STATE * N_DBIN
    order_p, order_r = tp.order.ravel(), (tr.order.ravel() if tr is not None else None)
    NB = b.pr.shape[0]
    pst_flat = pst.ravel() if pst is not None else None
    if (spec.p_cont > 0 or spec.anchor_share is not None) and pst is None:
        raise ValueError("p_cont > 0 needs the bank pre-states")
    out = np.empty((n_days, L), np.int32)
    anc_y = anc
    if spec.month_donor or spec.block_months:
        ystart = np.searchsorted(b.year, np.arange(int(b.year.max()) + 1))   # first bank day of each bank year
        if "mfol" not in carry:
            carry["mfol"] = np.zeros(L, bool)
    carry["anc_day"] = np.zeros((n_days, L), bool)   # anchored lanes per day (caller: `anc...r` real amounts)
    for d in range(n_days):
        if t == 0 and spec.anchor_month is not None:
            # month splice of 2015: lanes with u_mon < this month's share follow the real sequence (nested, shrinking
            # shares: a lane released in month m is never re-anchored)
            anc = anc_y | (carry["u_mon"] < spec.anchor_month[MONTH_OF_DOY[d]])
        carry["anc_day"][d] = anc
        s = state_of(wet, run, heavy).astype(np.int64)
        dj = np.clip(d + rng.integers(-DOY_BIN // 2, DOY_BIN // 2 + 1, L), 0, 364)
        kp = s * N_DBIN + dj // DOY_BIN
        kp_fb = fb[kp, cell].astype(np.int64)
        season = SEASON_OF_DOY[d]
        pending = np.ones(L, bool)
        pick = np.zeros(L, np.int64)
        if first and d == 0 and anc.any():
            st = spec.anchor_start[rng.integers(0, len(spec.anchor_start), int(anc.sum()))]
            pick[anc] = st
            pending[anc] = False
        blk_start = spec.block_months and (d == 0 or MONTH_OF_DOY[d] != MONTH_OF_DOY[d - 1]) \
            and MONTH_OF_DOY[d] % spec.block_months == 0
        if blk_start and spec.block_defer:
            # `dw`: draw the (stratified) donor years now, land each lane later at the end of its current dry spell
            todo = np.flatnonzero(pending & ~anc)
            u = lane_u(rng, cc, R, spec.strat_donor)[todo]
            if "blk_y" not in carry:
                carry["blk_y"] = np.zeros(L, np.int64)
                carry["blk_wait"] = np.zeros(L, bool)
                carry["blk_wd"] = np.zeros(L, np.int32)
                carry["blk_drift"] = np.zeros(DEFER_CAP + 1, np.int64)
            carry["blk_y"][todo] = np.minimum(np.searchsorted(spec.kcdf[t], u * spec.kcdf[t, -1], side="right"),
                                              len(ystart) - 1)
            # a lane still waiting from the previous block start keeps its wait count (so DEFER_CAP can bind)
            carry["blk_wd"][todo] = np.where(carry["blk_wait"][todo], carry["blk_wd"][todo], 0)
            carry["blk_wait"][todo] = True
            carry["mon_try"] = carry.get("mon_try", 0) + int(todo.size)
        if spec.block_defer and "blk_wait" in carry:
            # waiting lanes keep following their previous donor; a lane switches once yesterday was wet (its dry spell
            # is over) or after DEFER_CAP days, landing on a WET day of the new donor year near this day of year
            wt = carry["blk_wait"] & pending & ~anc
            ready = np.flatnonzero(wt & (wet | (carry["blk_wd"] >= DEFER_CAP)))
            if ready.size:
                y = carry["blk_y"][ready]
                e0 = np.minimum(ystart[y] + d, NB - 1)
                e = e0.copy()
                found = np.zeros(ready.size, bool)
                for off in sorted(range(-DEFER_SHIFT, DEFER_SHIFT + 1), key=abs):
                    eo = np.clip(e0 + off, 0, NB - 1)
                    m = ~found & (b.year[eo] == y) & b.valid[eo] & ((b.flag[eo, cell[ready]] & 1) == 1)
                    e[m] = eo[m]
                    found |= m
                ok = (b.year[e] == y) & b.valid[e]
                hit = ready[ok]
                pick[hit] = e[ok]
                pending[hit] = False
                carry["mfol"][hit] = True
                carry["blk_wait"][ready] = False
                np.add.at(carry["blk_drift"], np.minimum(carry["blk_wd"][ready], DEFER_CAP), 1)
                carry["mon_start"] = carry.get("mon_start", 0) + int(ok.sum())
                carry["blk_match"] = carry.get("blk_match", 0) + int(found.sum())
            carry["blk_wd"][carry["blk_wait"]] += 1
        if blk_start and not spec.block_defer and not spec.month_donor:
            # `blk<n>`: block start: every non-anchored lane lands on the same day of year of a kernel donor year
            mf = carry["mfol"]
            mf[:] = False
            todo = np.flatnonzero(pending & ~anc)
            if spec.strat_latin:
                # `sdl`: Latin square over (lane, block of the year): one random lane permutation per cell-year, block b
                # shifts it by b * R / n_blocks, so each lane's blocks sit in strata spread evenly over the kernel CDF
                nb = 12 // spec.block_months
                b_i = MONTH_OF_DOY[d] // spec.block_months
                if b_i == 0 or "lat_perm" not in carry:
                    carry["lat_perm"] = np.argsort(rng.random((cc, R)), axis=1)
                st = (carry["lat_perm"] + (b_i * R) // nb) % R
                u = ((st + rng.random((cc, 1))) / R).ravel()[todo]
            else:
                u = lane_u(rng, cc, R, spec.strat_donor)[todo]
            b_i = MONTH_OF_DOY[d] // spec.block_months
            if spec.mem_sigma > 0 and "mem_y" in carry and not (t == 0 and d == 0):
                # `m<s>`: season memory. Donor weight = forcing kernel x exp(-|P_y - S_lane|^2 / 2 s^2), with S_lane the
                # forced-anomaly state (region pr, tas) of the block the lane just followed and P_y the candidate's own
                # preceding block; stratified u on each lane's own CDF, every lane lands (no fallback)
                yp = carry["mem_y"][todo]
                reg = carry["mem_reg"][cell[todo]]
                nb = 12 // spec.block_months
                bo = (b_i - 1) % nb
                st = spec.mem_anom[np.maximum(yp, 0), bo, reg]                          # (n, 2)
                cand = spec.mem_prev[:, b_i][:, reg].transpose(1, 0, 2)                 # (n, NBY, 2)
                d2 = ((cand - st[:, None]) ** 2).sum(-1)
                f = np.exp(-0.5 * d2 / spec.mem_sigma ** 2)
                f = np.where(np.isfinite(f), f, 1.0)
                f[yp < 0] = 1.0
                if spec.mem_spell < 1.0:
                    # spell-aware boundary: candidates whose real pre-state at the landing day (dry / wet, run length,
                    # heavy) differs from the lane's current state are down-weighted by mem_spell
                    ec = np.minimum(ystart[np.arange(len(spec.kernel[t]))][None] + d, NB - 1)    # (1, NBY)
                    same = pst_flat[ec * cc + cell[todo][:, None]] == s[todo][:, None]
                    f = f * np.where(same, 1.0, spec.mem_spell)
                    carry["mem_spell_match"] = carry.get("mem_spell_match", 0.0) + float(
                        ((f * same) * spec.kernel[t][None]).sum() / max((f * spec.kernel[t][None]).sum(), 1e-12)) * todo.size
                wl = spec.kernel[t][None] * f
                cdf = np.cumsum(wl, axis=1)
                y = (cdf < (u * cdf[:, -1])[:, None]).sum(1)
                carry["mem_eff"] = carry.get("mem_eff", 0.0) + float((f * spec.kernel[t][None]).sum(1).mean()
                                                                     / spec.kernel[t].sum()) * todo.size
                carry["mem_n"] = carry.get("mem_n", 0) + int(todo.size)
            else:
                y = np.searchsorted(spec.kcdf[t], u * spec.kcdf[t, -1], side="right")
            y = np.minimum(y, len(ystart) - 1)
            if spec.perm_rho > 0:
                y = perm_reassign(rng, b, ystart, y, todo, cell, d, spec, carry, L)
            e = np.minimum(ystart[y] + d, NB - 1)
            ok = (b.year[e] == y) & b.valid[e]
            if spec.mem_sigma > 0:
                if "mem_y" not in carry:
                    carry["mem_y"] = np.full(L, -1, np.int64)
                carry["mem_y"][todo] = np.where(ok, y, -1)
            if spec.block_shift > 0:
                # `s<k>`: keep the (stratified) donor year, shift the landing day by the smallest |offset| <= k whose
                # real pre-state equals the lane's state (spells continue across the block edge); none -> offset 0
                found = np.zeros(todo.size, bool)
                e_m = e.copy()
                for off in sorted(range(-spec.block_shift, spec.block_shift + 1), key=abs):
                    eo = np.clip(e + off, 0, NB - 1)
                    m = (~found & (b.year[eo] == y) & b.valid[eo]
                         & (pst_flat[eo * cc + cell[todo]] == s[todo]))
                    e_m[m] = eo[m]
                    found |= m
                e = e_m
                carry["blk_match"] = carry.get("blk_match", 0) + int(found.sum())
            hit = todo[ok]
            pick[hit] = e[ok]
            pending[hit] = False
            mf[hit] = True
            carry["mon_start"] = carry.get("mon_start", 0) + int(mf.sum())
            carry["mon_try"] = carry.get("mon_try", 0) + int((~anc).sum())
        elif spec.month_donor and (d == 0 or MONTH_OF_DOY[d] != MONTH_OF_DOY[d - 1]) and \
                (not spec.block_months or MONTH_OF_DOY[d] % spec.block_months == 0):
            # with block_months (`mon_blk<n>`): the state-matched landing happens only at block starts (whole n-month
            # blocks); lanes that find no match in month_tries take ordinary jumps until the next block start
            # `mon`: month start: draw a kernel donor year, land on the same day of year if its real state matches
            mf = carry["mfol"]
            mf[:] = False
            todo = np.flatnonzero(pending & ~anc)
            for i_try in range(spec.month_tries):
                if todo.size == 0:
                    break
                u = lane_u(rng, cc, R, spec.strat_donor)[todo] if i_try == 0 else rng.random(todo.size)
                y = np.searchsorted(spec.kcdf[t], u * spec.kcdf[t, -1], side="right")
                y = np.minimum(y, len(ystart) - 1)
                e = np.minimum(ystart[y] + d, NB - 1)
                ok = (b.year[e] == y) & b.valid[e] & (pst_flat[e * cc + cell[todo]] == s[todo])
                hit = todo[ok]
                pick[hit] = e[ok]
                pending[hit] = False
                mf[hit] = True
                todo = todo[~ok]
            carry["mon_start"] = carry.get("mon_start", 0) + int(mf.sum())
            carry["mon_try"] = carry.get("mon_try", 0) + int((~anc).sum())
        fol = anc | carry["mfol"] if (spec.month_donor or spec.block_months) else anc
        if spec.p_cont > 0 or anc.any() or spec.month_donor or spec.block_months:
            prev = carry["prev"]
            nxt = np.minimum(prev + 1, NB - 1)
            match = pst_flat[nxt * cc + cell] == s
            if spec.anchor_follow:
                # the bank resets its run counter at a segment start while the lanes start "dry, run 1": without this
                # an anchored lane leaves the real sequence at the first state mismatch (often on day 2)
                match = match | anc
            if spec.month_donor or spec.block_months:
                match = match | carry["mfol"]
            carry["anc_mismatch"] = carry.get("anc_mismatch", 0) + int((anc & ~(pst_flat[nxt * cc + cell] == s) & (prev >= 0)).sum())
            carry["anc_days"] = carry.get("anc_days", 0) + int((anc & (prev >= 0)).sum())
            cont = ((prev >= 0) & (prev + 1 < NB) & b.valid[nxt] & match
                    & ((rng.random(L) < spec.p_cont) | fol) & pending)
            if beta is not None and spec.tilt_cont:
                ci = np.flatnonzero(cont & ~fol)
                if ci.size:
                    c_c = cell[ci]
                    f = np.clip(fwet_key[kp_fb[ci], c_c], 1e-3, 1 - 1e-3)
                    pt = tilted_p(f, beta[season, wet[ci].astype(np.int64), c_c],
                                  spec.g_target[t] - spec.g_bank[b.year[nxt[ci]]], spec.tilt_mode)
                    keep = rng.random(ci.size) < tilt_accept(f, pt, (b.flag[nxt[ci], c_c] & 1).astype(bool))
                    cont[ci[~keep]] = False
                    carry["cont_broken"] = carry.get("cont_broken", 0) + int((~keep).sum())
            pick[cont] = nxt[cont]
            pending[cont] = False
            carry["cont"] = carry.get("cont", 0) + int(cont.sum())
        for tr_i in range(spec.max_tries):
            idx = np.flatnonzero(pending)
            if idx.size == 0:
                break
            c_i = cell[idx]
            use_r = False
            if tr is not None:
                kr = reg[idx] * nk + kp[idx]
                n = tr.cnt[kr, c_i]
                use_r = n > 0
            npool = tp.cnt[kp_fb[idx], c_i]
            u = rng.random(idx.size)
            if tr is not None:
                pos_r = tr.off[kr, c_i] + (u * np.maximum(n, 1)).astype(np.int64)
                pos_p = tp.off[kp_fb[idx], c_i] + (u * npool).astype(np.int64)
                e = np.where(use_r, order_r[np.where(use_r, pos_r, 0) * cc + c_i],
                             order_p[pos_p * cc + c_i])
            else:
                pos_p = tp.off[kp_fb[idx], c_i] + (u * npool).astype(np.int64)
                e = order_p[pos_p * cc + c_i]
            pick[idx] = e
            carry["draws"] = carry.get("draws", 0) + idx.size
            if tr_i == spec.max_tries - 1:
                carry["forced"] = carry.get("forced", 0) + idx.size
                pending[idx] = False
                break
            w = kw[b.year[e]]
            if beta is not None:
                f = np.clip(fwet_key[kp_fb[idx], c_i], 1e-3, 1 - 1e-3)
                pt = tilted_p(f, beta[season, wet[idx].astype(np.int64), c_i],
                              spec.g_target[t] - spec.g_bank[b.year[e]], spec.tilt_mode)
                w = w * tilt_accept(f, pt, (b.flag[e, c_i] & 1).astype(bool))
            acc = rng.random(idx.size) < w
            pending[idx[acc]] = False
        out[d] = pick
        carry["prev"] = pick
        fl = b.flag[pick, cell]
        nwet = (fl & 1).astype(bool)
        run = np.where(nwet == wet, run + 1, 1).astype(np.int32)
        wet = nwet
        heavy = (fl >> 1).astype(np.int32)
    carry.update(wet=wet, run=run, heavy=heavy)
    return out


def wet_amount_table(b: Bank) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted real wet-day amounts (>= 1 mm, valid days) per (cell, 15-day bin) of a bank chunk, for `xl<l>`.
    Returns the flat sorted amounts, the start offset and the count per key (key = cell * N_DBIN + bin)."""
    cc = b.pr.shape[1]
    ok = (b.pr >= WET_THR) & b.valid[:, None]
    e, c = np.nonzero(ok)
    key = c.astype(np.int64) * N_DBIN + b.doy[e] // DOY_BIN
    amt = b.pr[e, c]
    o = np.lexsort((amt, key))
    cnt = np.bincount(key, minlength=cc * N_DBIN)
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return amt[o].astype(np.float32), off, cnt


def cross_amounts(rng: np.random.Generator, tab: tuple, cell: np.ndarray, doy: np.ndarray, level: float) -> np.ndarray:
    """`xl<l>`: an amount for each day lifted over 1 mm by the all-day map, drawn from the lowest `level` fraction of
    the bank's real wet-day amounts of the same cell and 15-day bin (quantile u * level, u uniform). Keys without
    wet days keep 1 mm."""
    amt, off, cnt = tab
    key = cell.astype(np.int64) * N_DBIN + doy // DOY_BIN
    n = cnt[key]
    i = off[key] + np.minimum((rng.random(len(key)) * level * n).astype(np.int64), np.maximum(n - 1, 0))
    return np.where(n > 0, amt[np.minimum(i, len(amt) - 1)], WET_THR).astype(np.float32)


def wet_qdm(x: np.ndarray, qs: np.ndarray, qt: np.ndarray, eps: float = 0.1) -> np.ndarray:
    """Analog arm's multiplicative quantile map on wet days only. x (...,) amounts; qs, qt (..., L) source / target
    knots per element. Wet days (>= 1 mm) stay >= 1 mm, dry days are unchanged."""
    qs = np.maximum.accumulate(np.maximum(qs, 0), axis=-1)
    r = (np.maximum(qt, 0) + eps) / (qs + eps)
    Lk = qs.shape[-1]
    i = (x[..., None] > qs).sum(-1).clip(1, Lk - 1)
    x0 = np.take_along_axis(qs, i[..., None] - 1, -1)[..., 0]
    x1 = np.take_along_axis(qs, i[..., None], -1)[..., 0]
    y0 = np.take_along_axis(r, i[..., None] - 1, -1)[..., 0]
    y1 = np.take_along_axis(r, i[..., None], -1)[..., 0]
    w = np.clip((x - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)
    out = x * (y0 + w * (y1 - y0))
    return np.where(x >= WET_THR, np.maximum(out, WET_THR), x).astype(np.float32)


def allday_qdm(x: np.ndarray, qs: np.ndarray, qt: np.ndarray, eps: float = 0.1) -> np.ndarray:
    """The analog arm's / v10's multiplicative quantile map on every day (days may cross 1 mm: the forced wet-frequency
    change is applied to every day). x (...,), qs / qt (..., L)."""
    qs = np.maximum.accumulate(np.maximum(qs, 0), axis=-1)
    r = (np.maximum(qt, 0) + eps) / (qs + eps)
    Lk = qs.shape[-1]
    i = (x[..., None] > qs).sum(-1).clip(1, Lk - 1)
    x0 = np.take_along_axis(qs, i[..., None] - 1, -1)[..., 0]
    x1 = np.take_along_axis(qs, i[..., None], -1)[..., 0]
    y0 = np.take_along_axis(r, i[..., None] - 1, -1)[..., 0]
    y1 = np.take_along_axis(r, i[..., None], -1)[..., 0]
    w = np.clip((x - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)
    return (x * (y0 + w * (y1 - y0))).astype(np.float32)


def pr_indices_year(prm: np.ndarray, prev4: np.ndarray | None, pr95: np.ndarray) -> dict[str, np.ndarray]:
    """The six precipitation indices of climx.indices.annual_indices for one year. prm (D, X); prev4 (4, X) last four
    days of the previous year (None for the first year: Rx5day windows start on day 5, as in annual_indices);
    pr95 (D, X) wet-day threshold at each day of year."""
    from .indices import _longest_run

    if prev4 is None:
        c = np.cumsum(np.concatenate([np.zeros((1,) + prm.shape[1:]), prm]), axis=0)
        rx5 = (c[5:] - c[:-5]).max(0)
    else:
        z = np.concatenate([prev4, prm])
        c = np.cumsum(np.concatenate([np.zeros((1,) + z.shape[1:]), z]), axis=0)
        rx5 = (c[5:] - c[:-5]).max(0)
    wet = prm >= WET_THR
    n = wet.sum(0)
    return {"Rx5day": rx5, "CDD": _longest_run(prm < WET_THR), "CWD": _longest_run(wet),
            "R95p": np.where(prm > pr95, prm, 0).sum(0),
            "SDII": np.where(n > 0, np.where(wet, prm, 0).sum(0) / np.maximum(n, 1), 0), "R10mm": (prm >= 10).sum(0)}


PR_INDICES = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
