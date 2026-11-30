"""Selection of the rank-size law by Cumulative Second-order eps-Stochastic Dominance (Sect. 3.3).

For a law f, X = -RMSE^(f) is a "fitting performance" variable (larger is better).
With N equally likely observations, CVaR_{k/N}(X) is the average of the k
largest RMSE values of f, i.e. the average error over its k worst fits.

  X SSD-dominates Y  <=>  CVaR_{k/N}(X) <= CVaR_{k/N}(Y)  for every k      (Eq. 17)

The signed dominance index of Eq. (20) is
  D(X, Y) = max_t  sum_{j<=t} d_(j),   d_k = CVaR_{k/N}(X) - CVaR_{k/N}(Y),
with the d_k sorted in non-increasing order. D <= 0 means exact SSD; when D > 0,
X CS-eps-SD-dominates Y for every eps >= D. Law f is preferred to g when
D(f, g) < D(g, f) (Eq. 22).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cvar_profile(errors: np.ndarray) -> np.ndarray:
    """CVaR_{k/N}, k = 1..N: mean of the k largest errors."""
    e = np.sort(np.asarray(errors, float))[::-1]
    return np.cumsum(e) / np.arange(1, len(e) + 1)


def signed_dominance_index(err_f: np.ndarray, err_g: np.ndarray) -> float:
    """D(X^(f), X^(g)) of Eq. (20); err_* are the RMSE samples (same size N)."""
    d = cvar_profile(err_f) - cvar_profile(err_g)
    d = np.sort(d)[::-1]
    return float(np.max(np.cumsum(d)))


def dominance_matrix(errors: dict[str, np.ndarray]) -> pd.DataFrame:
    """Table 7: entry (i, j) = D(X^(i), X^(j))."""
    names = list(errors)
    m = pd.DataFrame(np.nan, index=names, columns=names)
    for f in names:
        for g in names:
            if f != g:
                m.loc[f, g] = signed_dominance_index(errors[f], errors[g])
    return m


def select_law(errors: dict[str, np.ndarray]) -> tuple[str, pd.DataFrame]:
    """Pairwise winner: the law preferred (Eq. 22) to every competitor.

    If no law beats all the others (no Condorcet winner), the law with the most
    pairwise wins is returned, ties broken by the smallest mean RMSE.
    """
    m = dominance_matrix(errors)
    names = list(errors)
    wins = {f: sum(m.loc[f, g] < m.loc[g, f] for g in names if g != f) for f in names}
    best = max(names, key=lambda f: (wins[f], -np.mean(errors[f])))
    return best, m
