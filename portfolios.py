"""The four long-only portfolio models of Sect. 3.1.

All portfolios satisfy the full-investment and long-only constraints
x in Delta = {x : sum(x) = 1, x >= 0}.

Minimum-risk strategies     : GMV, minimum-CVaR
Risk-diversification        : Risk Parity (RP), Most Diversified Portfolio (MDP)
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize

MODELS = ["GMV", "CVaR", "RP", "MDP"]
STRATEGY = {"GMV": "min-risk", "CVaR": "min-risk", "RP": "risk-div", "MDP": "risk-div"}

_ZERO = 1e-8  # weights below this are set to 0 (solver noise)


def _clean(x: np.ndarray) -> np.ndarray:
    x = np.where(x < _ZERO, 0.0, x)
    return x / x.sum()


def gmv(sigma: np.ndarray) -> np.ndarray:
    """Global Minimum-Variance portfolio, Eq. (1): min x' S x  s.t. x in Delta.

    This is the long-only GMV of the Portfolio Construction course (section 10.6).
    Without the constraint x >= 0 it would be S^{-1} 1 / (1' S^{-1} 1).
    """
    n = sigma.shape[0]
    x = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(sigma))), [cp.sum(x) == 1, x >= 0])
    prob.solve(solver=cp.CLARABEL)
    return _clean(np.asarray(x.value).ravel())


def min_cvar(returns: np.ndarray, delta: float = 0.05) -> np.ndarray:
    """Minimum-CVaR portfolio, Eq. (4) (Rockafellar and Uryasev, 2000).

    Linear programme over T equally likely historical scenarios:
        min  zeta + 1/(delta T) sum_t d_t
        s.t. d_t >= -r_t' x - zeta,  d_t >= 0,  x in Delta.
    """
    t_obs, n = returns.shape
    x = cp.Variable(n)
    zeta = cp.Variable()
    d = cp.Variable(t_obs)
    cons = [d >= -returns @ x - zeta, d >= 0, cp.sum(x) == 1, x >= 0]
    prob = cp.Problem(cp.Minimize(zeta + cp.sum(d) / (delta * t_obs)), cons)
    prob.solve(solver=cp.HIGHS, verbose=False)
    return _clean(np.asarray(x.value).ravel())


def risk_parity(sigma: np.ndarray) -> np.ndarray:
    """Risk Parity portfolio, Eq. (6): equal total risk contributions x_k (S x)_k.

    The paper solves the least-squares problem (7). We use the equivalent convex
    programme of Spinu (2013), whose unique solution gives exact equal risk
    contributions:  min_y  1/2 y' S y - (1/n) sum_k log y_k,  then x = y / sum(y).
    """
    n = sigma.shape[0]
    b = np.full(n, 1.0 / n)
    y0 = 1.0 / np.sqrt(np.diag(sigma))
    y0 = y0 / np.sqrt(y0 @ sigma @ y0)

    def f(y):
        return 0.5 * y @ sigma @ y - b @ np.log(y)

    def grad(y):
        return sigma @ y - b / y

    res = minimize(f, y0, jac=grad, method="L-BFGS-B", bounds=[(1e-12, None)] * n,
                   options={"maxiter": 10_000, "ftol": 1e-15, "gtol": 1e-12})
    return _clean(res.x)


def most_diversified(sigma: np.ndarray) -> np.ndarray:
    """Most Diversified Portfolio, Eq. (9): max DR(x) = x' sigma_vec / sqrt(x' S x).

    Long-only MDP is the solution of the convex QP (Choueifaty et al., 2013)
        min_y y' S y  s.t.  sigma_vec' y = 1, y >= 0,   then x = y / sum(y).
    """
    n = sigma.shape[0]
    vol = np.sqrt(np.diag(sigma))
    y = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(sigma))), [vol @ y == 1, y >= 0])
    prob.solve(solver=cp.CLARABEL)
    return _clean(np.asarray(y.value).ravel())


def risk_contributions(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Total risk contributions TRC_k = x_k (S x)_k / sigma(x), Eq. (5)."""
    return x * (sigma @ x) / np.sqrt(x @ sigma @ x)


def diversification_ratio(x: np.ndarray, sigma: np.ndarray) -> float:
    """DR(x) of Eq. (8)."""
    return float(x @ np.sqrt(np.diag(sigma)) / np.sqrt(x @ sigma @ x))


def all_portfolios(window_returns: np.ndarray, sigma: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Weights of the four models for one estimation window (T x n returns)."""
    if sigma is None:
        sigma = np.cov(window_returns, rowvar=False)
    return {
        "GMV": gmv(sigma),
        "CVaR": min_cvar(window_returns),
        "RP": risk_parity(sigma),
        "MDP": most_diversified(sigma),
    }
