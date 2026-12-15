import numpy as np
n = 86


def smoother(half: int, loo: bool) -> np.ndarray:
    W = np.zeros((n, n))
    for t in range(n):
        s = np.arange(max(0, t - half), min(n, t + half + 1))
        if loo:
            s = s[s != t]
        X = np.stack([np.ones(len(s)), s - t], 1)
        W[t, s] = np.linalg.pinv(X)[0]
    return W


W = smoother(10, False)
Wl = smoother(10, True)
trWW = np.trace(W.T @ W) / n
IW = np.eye(n) - W
trII = np.trace(IW.T @ IW) / n


