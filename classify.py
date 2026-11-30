"""Reverse engineering with a Random Forest (Sect. 3.4).

Each observation is one (model m, window q) pair; its features are the
calibrated parameters of the selected rank-size law, its label is either the
generating model (GMV, CVaR, RP, MDP) or its strategy class (min-risk vs
risk-diversification).

Validation: blocked cross-validation with an embargo. Whole windows go to the
training or the test set, and training windows closer than h = ceil(L/s) - 1
windows to the test block are removed, because they share daily returns with it
(Eq. 24). The law is selected again inside each training set.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from .dominance import select_law
from .portfolios import MODELS, STRATEGY
from .ranksize import LAW_NAMES, LAWS

SEED = 12345


def embargo(length: int, step: int) -> int:
    """h = ceil(L / s) - 1, Eq. (24)."""
    return math.ceil(length / step) - 1


def make_forest() -> RandomForestClassifier:
    # 500 trees and a minimum leaf size of 3, as in the paper. scikit-learn
    # splits with the Gini criterion; the paper (MATLAB) uses the curvature test.
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=-1)


def _select_on(fits: pd.DataFrame, windows: np.ndarray) -> str:
    sub = fits[fits["window"].isin(windows)]
    errors = {law: sub.loc[sub["law"] == law, "rmse"].to_numpy() for law in LAW_NAMES}
    return select_law(errors)[0]


def _features(fits: pd.DataFrame, law: str) -> pd.DataFrame:
    sub = fits[fits["law"] == law].sort_values(["window", "model"])
    X = pd.DataFrame(np.vstack(sub["theta"].to_numpy()), columns=list(LAWS[law].params))
    X["window"] = sub["window"].to_numpy()
    X["model"] = sub["model"].to_numpy()
    X["strategy"] = X["model"].map(STRATEGY)
    return X


def _run_split(fits, train_w, test_w, task, law=None):
    law = law or _select_on(fits, train_w)
    data = _features(fits, law)
    cols = list(LAWS[law].params)
    tr = data[data["window"].isin(train_w)]
    te = data[data["window"].isin(test_w)]
    clf = make_forest().fit(tr[cols], tr[task])
    return law, te[task].to_numpy(), clf.predict(te[cols])


def blocked_cv(fits: pd.DataFrame, n_windows: int, h: int, task: str, n_blocks: int = 5) -> dict:
    """Blocked cross-validation with embargo (main design of the paper)."""
    blocks = np.array_split(np.arange(n_windows), n_blocks)
    acc, laws, y_true, y_pred = [], [], [], []
    for b in blocks:
        lo, hi = b[0], b[-1]
        train_w = np.array([q for q in range(n_windows) if q <= lo - h - 1 or q >= hi + h + 1])
        law, yt, yp = _run_split(fits, train_w, b, task)
        laws.append(law)
        acc.append(np.mean(yt == yp))
        y_true.extend(yt)
        y_pred.extend(yp)
    return _summary(acc, laws, y_true, y_pred, task, blocks)


def walk_forward(fits: pd.DataFrame, n_windows: int, h: int, task: str, block_size: int = 18) -> dict:
    """Robustness: train only on windows that precede the test block (minus the embargo)."""
    acc, laws, y_true, y_pred, blocks = [], [], [], [], []
    for lo in range(0, n_windows, block_size):
        b = np.arange(lo, min(lo + block_size, n_windows))
        train_w = np.arange(0, max(lo - h, 0))
        if len(train_w) < block_size:  # not enough history yet
            continue
        law, yt, yp = _run_split(fits, train_w, b, task)
        laws.append(law)
        acc.append(np.mean(yt == yp))
        y_true.extend(yt)
        y_pred.extend(yp)
        blocks.append(b)
    return _summary(acc, laws, y_true, y_pred, task, blocks)


def random_holdout(fits: pd.DataFrame, law: str, task: str, test_size: float = 0.2) -> float:
    """Robustness: random split of individual observations, ignoring time overlap (optimistic)."""
    data = _features(fits, law)
    cols = list(LAWS[law].params)
    rng = np.random.default_rng(SEED)
    test = rng.random(len(data)) < test_size
    clf = make_forest().fit(data.loc[~test, cols], data.loc[~test, task])
    return float(np.mean(clf.predict(data.loc[test, cols]) == data.loc[test, task]))


def _summary(acc, laws, y_true, y_pred, task, blocks) -> dict:
    acc = np.array(acc)
    v = len(acc)
    half = stats.t.ppf(0.975, v - 1) * acc.std(ddof=1) / np.sqrt(v) if v > 1 else np.nan
    labels = MODELS if task == "model" else ["min-risk", "risk-div"]
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    recall = pd.Series(np.diag(cm) / cm.sum(axis=1).to_numpy(), index=labels)
    return {
        "task": task,
        "block_accuracy": acc,
        "mean": acc.mean(),
        "std": acc.std(ddof=1) if v > 1 else np.nan,
        "ci": (acc.mean() - half, acc.mean() + half),
        "laws": laws,
        "confusion": cm,
        "recall": recall,
        "blocks": [(int(b[0]), int(b[-1])) for b in blocks],
    }
