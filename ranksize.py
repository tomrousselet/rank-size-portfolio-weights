"""Rank-size laws of Table 1 and their calibration (Sect. 3.2).

The sorted weights x_(1) >= ... >= x_(n) are fitted by nonlinear least squares,
Eq. (10), with the Trust Region Reflective algorithm (scipy's method="trf"),
started from the best point of a grid search, as in the paper.

To keep the grid small, the parameters that enter linearly (scale A, B, D, E, F
and the shift C) are not put on the grid: for each grid value of the nonlinear
parameters they are obtained in closed form by least squares.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

INF = np.inf


@dataclass(frozen=True)
class Law:
    name: str
    params: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


LAWS = {
    "Exp": Law("Exp", ("A", "alpha"), (0, 0), (INF, INF)),
    "Power": Law("Power", ("B", "beta"), (0, 0), (INF, INF)),
    "ShPower": Law("ShPower", ("B", "beta", "C"), (0, 0, -INF), (INF, INF, INF)),
    "DGBD": Law("DGBD", ("D", "gamma", "xi"), (0, 0, 0), (INF, INF, INF)),
    "ZML": Law("ZML", ("E", "eta", "lambda"), (0, 0, 0), (INF, INF, INF)),
    "Poly": Law("Poly", ("p1", "p2", "p3", "p4"), (-INF,) * 4, (INF,) * 4),
    "Uni": Law("Uni", ("F", "Psi", "Phi", "zeta1", "zeta2"), (0,) * 5, (INF,) * 5),
}
LAW_NAMES = list(LAWS)


def predict(law: str, theta: np.ndarray, r: np.ndarray, n: int) -> np.ndarray:
    """y = f(r; theta) for the specifications of Table 1."""
    t = theta
    if law == "Exp":
        return t[0] * np.exp(-t[1] * r)
    if law == "Power":
        return t[0] / r ** t[1]
    if law == "ShPower":
        return t[0] / r ** t[1] + t[2]
    if law == "DGBD":
        return t[0] * (n + 1 - r) ** t[1] / r ** t[2]
    if law == "ZML":
        return t[0] / (r + t[1]) ** t[2]
    if law == "Poly":
        return ((t[0] * r + t[1]) * r + t[2]) * r + t[3]
    if law == "Uni":
        return t[0] * (n + 1 - r + t[1]) ** t[3] / (n * (r + t[2])) ** t[4]
    raise ValueError(law)


# ---------------------------------------------------------------- grid search
def _scale(shape: np.ndarray, y: np.ndarray) -> float:
    """Best non-negative scale s for y ~ s * shape."""
    den = shape @ shape
    return max(0.0, float(shape @ y / den)) if den > 0 else 0.0


def _grid_start(law: str, r: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    best, best_sse = None, INF

    def consider(theta):
        nonlocal best, best_sse
        sse = float(np.sum((y - predict(law, theta, r, n)) ** 2))
        if np.isfinite(sse) and sse < best_sse:
            best, best_sse = np.asarray(theta, float), sse

    expo = np.linspace(0, 5, 26)
    shift = np.array([0, 0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 100])
    if law == "Exp":
        for a in np.concatenate([[0], np.logspace(-3, 1, 40)]):
            s = np.exp(-a * r)
            consider([_scale(s, y), a])
    elif law == "Power":
        for b in expo:
            s = r ** -b
            consider([_scale(s, y), b])
    elif law == "ShPower":
        for b in expo:
            X = np.column_stack([r ** -b, np.ones_like(r)])
            (B, C), *_ = np.linalg.lstsq(X, y, rcond=None)
            consider([max(B, 0.0), b, C])
    elif law == "DGBD":
        for g, xi in itertools.product(np.linspace(0, 3, 16), expo):
            s = (n + 1 - r) ** g / r ** xi
            consider([_scale(s, y), g, xi])
    elif law == "ZML":
        for eta, lam in itertools.product(shift, np.linspace(0, 10, 41)):
            s = 1 / (r + eta) ** lam
            consider([_scale(s, y), eta, lam])
    elif law == "Uni":
        for psi, phi, z1, z2 in itertools.product([0, 0.1, 1, 10], [0, 0.1, 1, 10],
                                                  np.linspace(0, 3, 7), np.linspace(0, 5, 11)):
            s = (n + 1 - r + psi) ** z1 / (n * (r + phi)) ** z2
            consider([_scale(s, y), psi, phi, z1, z2])
    return best


# ---------------------------------------------------------------- calibration
@dataclass
class Fit:
    law: str
    theta: np.ndarray
    rmse: float
    mae: float
    r2: float
    aic: float


def goodness_of_fit(y: np.ndarray, yhat: np.ndarray, p: int) -> tuple[float, float, float, float]:
    """RMSE (dof-adjusted), MAE, R^2 and AIC, Eqs. (11)-(14)."""
    n = len(y)
    e = y - yhat
    rss = float(e @ e)
    rmse = np.sqrt(rss / (n - p))
    mae = float(np.mean(np.abs(e)))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss if tss > 0 else np.nan
    aic = n * np.log(max(rss, 1e-300) / n) + 2 * p
    return rmse, mae, r2, aic


def fit_law(law: str, weights: np.ndarray) -> Fit:
    """Fit one rank-size law to a weight vector (sorted inside)."""
    y = np.sort(np.asarray(weights, float))[::-1]
    n = len(y)
    r = np.arange(1, n + 1, dtype=float)
    spec = LAWS[law]
    if law == "Poly":  # linear in its parameters: ordinary least squares is exact
        theta = np.polyfit(r, y, 3)
    else:
        x0 = _grid_start(law, r, y, n)
        lb, ub = np.array(spec.lower, float), np.array(spec.upper, float)
        x0 = np.clip(x0, lb, ub)
        res = least_squares(lambda t: predict(law, t, r, n) - y, x0, bounds=(lb, ub),
                            method="trf", x_scale="jac", max_nfev=2000)
        theta = res.x
        # keep the grid point if TRR did not improve on it
        if np.sum(res.fun ** 2) > np.sum((predict(law, x0, r, n) - y) ** 2):
            theta = x0
    yhat = predict(law, theta, r, n)
    return Fit(law, theta, *goodness_of_fit(y, yhat, len(spec.params)))


def fit_all(weights: np.ndarray) -> dict[str, Fit]:
    return {law: fit_law(law, weights) for law in LAW_NAMES}
