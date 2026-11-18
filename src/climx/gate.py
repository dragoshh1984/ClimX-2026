"""ROGII shrinkage-gate router, ported from wells to grid cells.

  w*   = convex NNLS weights over all training cells/years/indices      (one global recipe)
  Ê_m  = per-member LightGBM: label-free cell descriptors -> log error  (predicted error per cell)
  G_c  = softmax(-beta * Ê_c)                                          (per-cell recipe)
  W_c  = (1 - lam) * w* + lam * G_c                                     (lam = 0.25, beta = 2.0, a priori)

The per-cell weights are applied as *realization allocation*: cell c draws a share W_c,m of its
realizations from member m, so the unweighted realization mean equals sum_m W_c,m * member_m.
Same weights for every index (no per-index generator choice).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import nnls

LAM, BETA = 0.25, 2.0
ERR_EPS = 1e-3
LGB_ROUNDS = 200
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_data_in_leaf=10,
                  bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, seed=42, verbose=-1,
                  num_threads=4)

Preds = dict[str, dict[str, np.ndarray]]   # member -> index -> (Y, C)


def cell_nmse(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> np.ndarray:
    """(C,) mean over valid indices of MSE/Var(truth) — the per-cell error the metric rewards."""
    acc, cnt = 0.0, 0.0
    for k, y in truth.items():
        var = y.var(axis=0)
        valid = var > 1e-6
        mse = ((pred[k] - y) ** 2).mean(axis=0)
        acc = acc + np.where(valid, mse / np.maximum(var, 1e-6), 0.0)
        cnt = cnt + valid
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def descriptors(P: Preds, members: tuple[str, ...], sigma: dict[str, np.ndarray],
                static: np.ndarray) -> np.ndarray:
    """(C, F) label-free features. sigma: index -> (C,) historical interannual std (scale)."""
    keys = list(sigma)
    Z = np.stack([np.stack([P[m][k] / sigma[k][None] for k in keys]) for m in members])  # (M, K, Y, C)
    cons = Z.mean(axis=0)
    spread = Z.std(axis=0)                                  # (K, Y, C)
    feats = [spread.mean(axis=(0, 1)), spread.mean(axis=0).max(axis=0), spread[:, -20:].mean(axis=(0, 1))]
    for i in range(len(members)):
        dev = (Z[i] - cons).mean(axis=0)                    # (Y, C) signed deviation from consensus
        feats += [dev.mean(axis=0), dev.std(axis=0), np.abs(Z[i] - cons).mean(axis=(0, 1))]
    return np.column_stack(feats + [static])


def convex_nnls(blocks: list[tuple[Preds, dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]],
                members: tuple[str, ...]) -> np.ndarray:
    """blocks: (preds, truth, sigma, cell mask). Scaled residual NNLS, then normalized to sum 1."""
    A_rows, b_rows = [], []
    for P, truth, sigma, cells in blocks:
        for k, y in truth.items():
            s = sigma[k][cells]
            A_rows.append(np.stack([(P[m][k][:, cells] / s).ravel() for m in members], axis=1))
            b_rows.append((y[:, cells] / s).ravel())
    w, _ = nnls(np.concatenate(A_rows), np.concatenate(b_rows))
    if w.sum() <= 0:
        raise RuntimeError("NNLS returned all-zero weights")
    return w / w.sum()


class Gate:
    def __init__(self, members: tuple[str, ...]) -> None:
        self.members = members
        self.models: list[lgb.Booster] = []
        self.w_star: np.ndarray | None = None
        self.train_rmse: list[float] = []

    def fit(self, X: np.ndarray, log_err: np.ndarray, w_star: np.ndarray) -> "Gate":
        """X: (N, F) descriptors of training cells; log_err: (N, M)."""
        self.w_star = w_star
        self.models, self.train_rmse = [], []
        for i in range(len(self.members)):
            mdl = lgb.train(LGB_PARAMS, lgb.Dataset(X, log_err[:, i]), num_boost_round=LGB_ROUNDS)
            self.models.append(mdl)
            self.train_rmse.append(float(np.sqrt(np.mean((mdl.predict(X) - log_err[:, i]) ** 2))))
        return self

    def predicted_log_error(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.models])

    def weights(self, X: np.ndarray, lam: float = LAM, beta: float = BETA) -> np.ndarray:
        if self.w_star is None:
            raise RuntimeError("Gate not fitted")
        e = self.predicted_log_error(X)
        g = np.exp(-beta * (e - e.min(axis=1, keepdims=True)))
        g /= g.sum(axis=1, keepdims=True)
        return (1 - lam) * self.w_star[None] + lam * g


def mix(P: Preds, members: tuple[str, ...], W: np.ndarray) -> dict[str, np.ndarray]:
    """W: (C, M) or (M,). Realization-allocation mixture of member index predictions."""
    W = np.broadcast_to(W, (next(iter(P.values()))["FD"].shape[1], len(members)))
    keys = P[members[0]].keys()
    return {k: sum(W[None, :, i] * P[m][k] for i, m in enumerate(members)) for k in keys}
