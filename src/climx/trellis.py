"""ROGII drift corrector, ported from depth shift to donor-year shift.

ROGII: unknown = shift delta (ft) between predicted TVT and truth; emission = how well the typewell
(reference log) read at prediction+delta explains the measured GR; slow-drift + small-shift priors;
forward-backward; POSTERIOR MEAN (not Viterbi); shrink by heel->toe vs toe->heel disagreement,
omega = 1 / (1 + d/2).

ClimX: unknown = shift delta (years) of the donor lookup away from the GMT-matched year u0(t);
emission = how well the donor's realized regional climate at u0(t)+delta (the "typewell": smoothed
annual tas/pr per cell, from training truth) matches the target's expected regional climate (pattern
scaling with local aerosols — the "measured log"); same priors, same posterior mean, same shrinkage.
All constants are fixed a priori (not tuned on the CV folds).
"""
from __future__ import annotations

import numpy as np

SHIFTS = np.arange(-12, 13)
DRIFT_SD = 1.0       # years per target year
PRIOR_SD = 6.0       # years
N_EFF = 10.0         # effective independent cells in the emission (sharpness)


def emission_loglik(expected: np.ndarray, reference: np.ndarray, u0: np.ndarray) -> np.ndarray:
    """expected: (T, F) z-scored target climate; reference: (U, F) z-scored donor climate;
    u0: (T,) matched donor years. Returns (T, S) log-likelihood over SHIFTS."""
    n_u = reference.shape[0]
    D = np.empty((len(u0), len(SHIFTS)))
    for j, s in enumerate(SHIFTS):
        u = np.clip(u0 + s, 0, n_u - 1)
        D[:, j] = ((expected - reference[u]) ** 2).mean(axis=1)
    scale = np.median(D.min(axis=1)) + 1e-9
    ll = -N_EFF * D / (2 * scale)
    # shifts that fall off the donor series are not real candidates
    off = (u0[:, None] + SHIFTS[None]) < 0
    off |= (u0[:, None] + SHIFTS[None]) > n_u - 1
    ll[off] = -np.inf
    return ll + (-0.5 * (SHIFTS / PRIOR_SD) ** 2)[None]


def _transition() -> np.ndarray:
    d = SHIFTS[:, None] - SHIFTS[None]
    T = np.exp(-0.5 * (d / DRIFT_SD) ** 2)
    return T / T.sum(axis=1, keepdims=True)


def _filter(ll: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Normalized forward messages alpha_t(s) = p(s_t | e_1..t)."""
    lik = np.exp(ll - ll.max(axis=1, keepdims=True))
    a = np.empty_like(lik)
    prev = np.full(lik.shape[1], 1.0 / lik.shape[1])
    for t in range(len(lik)):
        p = (prev @ T) * lik[t]
        if p.sum() <= 0:
            p = lik[t] + 1e-300
        a[t] = p / p.sum()
        prev = a[t]
    return a


def decode(ll: np.ndarray) -> dict[str, np.ndarray | float]:
    T = _transition()
    fwd = _filter(ll, T)
    bwd = _filter(ll[::-1], T.T)[::-1]
    # smoothing posterior = forward * backward-likelihood; with a symmetric chain this equals
    # fwd * bwd / prior_t. Use the standard beta recursion for exactness.
    lik = np.exp(ll - ll.max(axis=1, keepdims=True))
    beta = np.ones_like(lik)
    for t in range(len(lik) - 2, -1, -1):
        b = T @ (lik[t + 1] * beta[t + 1])
        beta[t] = b / b.sum()
    post = fwd * beta
    post /= post.sum(axis=1, keepdims=True)
    mean_post = post @ SHIFTS
    mean_f, mean_b = fwd @ SHIFTS, bwd @ SHIFTS
    gap = float(np.mean(np.abs(mean_f - mean_b)))
    omega = 1.0 / (1.0 + gap / 2.0)
    return {"posterior": post, "posterior_mean": mean_post, "forward_mean": mean_f, "backward_mean": mean_b,
            "gap": gap, "omega": omega, "shift": np.rint(omega * mean_post).astype(int)}
