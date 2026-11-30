"""Replicates arXiv:2611.34171 (rank-size analysis of optimal portfolio weights).

Usage
-----
    python main.py                    # 20 S&P 500 stocks bundled with skfolio, 2009-2022
    python main.py --source yahoo     # Dow Jones constituents (Dec 2023), 2009-2023, via yfinance

Outputs go to results/ (tables as CSV and LaTeX, figures as PDF and PNG, a JSON summary).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src import classify
from src.data import linear_returns, load_prices, rolling_windows
from src.dominance import cvar_profile, select_law
from src.portfolios import MODELS, all_portfolios, gmv
from src.ranksize import LAW_NAMES, LAWS, fit_all, fit_law, predict

# Categorical colours (fixed order): one per portfolio model, one per law.
MODEL_COLORS = {"GMV": "#257de0", "CVaR": "#f47230", "RP": "#00b894", "MDP": "#6a4ce2"}
LAW_COLORS = dict(zip(LAW_NAMES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#ee7fac", "#6a4ce2"]))
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
    "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 150,
})


LABELS = {
    "fr": {"sorted": "poids triés", "fitted": "{law} ajustée", "weight": "poids $x_{{(r)}}$", "rank": "rang $r$",
           "tail": r"niveau de queue $\delta_k = k/N$", "cvar": r"CVaR$_{\delta_k}$ du RMSE (moyenne des $k$ pires)",
           "pred": "prédit", "true": "vrai", "mean_w": "poids moyen au rang $r$", "strategy": "stratégie", "model": "modèle"},
    "en": {"sorted": "sorted weights", "fitted": "fitted {law}", "weight": "weight $x_{{(r)}}$", "rank": "rank $r$",
           "tail": r"tail level $\delta_k = k/N$", "cvar": r"CVaR$_{\delta_k}$ of RMSE (mean of the $k$ worst)",
           "pred": "predicted", "true": "actual", "mean_w": "mean weight at rank $r$", "strategy": "strategy", "model": "model"},
}
T = LABELS["fr"]


def savefig(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- step 1-2
def compute_weights(returns: pd.DataFrame, windows) -> pd.DataFrame:
    rows = []
    R = returns.to_numpy()
    for q, w in enumerate(windows):
        for model, x in all_portfolios(R[w]).items():
            rows.append({"window": q, "model": model, "end_date": returns.index[w.stop - 1], **dict(zip(returns.columns, x))})
    return pd.DataFrame(rows)


def compute_fits(weights: pd.DataFrame, assets) -> pd.DataFrame:
    rows = []
    for _, row in weights.iterrows():
        for law, fit in fit_all(row[assets].to_numpy(float)).items():
            rows.append({"window": row["window"], "model": row["model"], "law": law, "theta": fit.theta,
                         "rmse": fit.rmse, "mae": fit.mae, "r2": fit.r2, "aic": fit.aic})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def gof_tables(fits: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    """Tables 3-6: mean, std, median, min, max of each measure, pooled over models and windows."""
    tables = {}
    for m in ["r2", "rmse", "mae", "aic"]:
        t = fits.groupby("law")[m].agg(["mean", "std", "median", "min", "max"]).loc[LAW_NAMES]
        t.to_csv(out / f"gof_{m}.csv")
        tables[m] = t
    return tables


def to_latex(df: pd.DataFrame, path: Path, fmt: str = "{:.4f}"):
    path.write_text(df.to_latex(float_format=lambda v: fmt.format(v), na_rep="--"))


# ---------------------------------------------------------------- figures
def fig_example_fits(weights, fits, assets, law, q, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2), sharex=True)
    for ax, model in zip(axes.ravel(), MODELS):
        x = np.sort(weights.query("window == @q and model == @model")[assets].to_numpy(float).ravel())[::-1]
        r = np.arange(1, len(x) + 1)
        theta = fits.query("window == @q and model == @model and law == @law")["theta"].iloc[0]
        ax.plot(r, x, "o", ms=4, color=MODEL_COLORS[model], label=T["sorted"])
        rr = np.linspace(1, len(x), 300)
        ax.plot(rr, predict(law, theta, rr, len(x)), "-", lw=1.6, color="#191919", label=T["fitted"].format(law=law))
        ax.set_title(f"{model}", loc="left", fontsize=9)
        ax.set_ylabel(T["weight"])
    for ax in axes[1]:
        ax.set_xlabel(T["rank"])
    axes[0, 0].legend(loc="upper right")
    savefig(fig, out, "fig1_example_fits")


def fig_cvar_profiles(fits, out):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for law in LAW_NAMES:
        e = fits.loc[fits["law"] == law, "rmse"].to_numpy()
        prof = cvar_profile(e)
        delta = np.arange(1, len(e) + 1) / len(e)
        ax.plot(delta, prof, lw=1.8, color=LAW_COLORS[law], label=law)
    ax.set_yscale("log")
    ax.set_xlabel(T["tail"])
    ax.set_ylabel(T["cvar"])
    ax.legend(ncol=4, loc="upper right")
    savefig(fig, out, "fig2_cvar_profiles")


def fig_confusion(cm: pd.DataFrame, title: str, out: Path, name: str):
    fig, ax = plt.subplots(figsize=(3.6, 3.2) if len(cm) == 4 else (2.8, 2.4))
    share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, int(cm.iat[i, j]), ha="center", va="center",
                    color="white" if share[i, j] > 0.55 else "#191919", fontsize=9)
    ax.set_xticks(range(len(cm)), cm.columns)
    ax.set_yticks(range(len(cm)), cm.index)
    ax.set_xlabel(T["pred"])
    ax.set_ylabel(T["true"])
    ax.grid(False)
    ax.set_title(title, loc="left", fontsize=9)
    savefig(fig, out, name)


def fig_parameters(fits, law, out):
    """Scatter of the selected law's parameters, coloured by generating model."""
    params = LAWS[law].params
    data = fits[fits["law"] == law]
    th = np.vstack(data["theta"].to_numpy())
    pairs = [(0, 1), (0, 2), (1, 2)] if len(params) >= 3 else [(0, 1)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.0 * len(pairs), 2.9))
    axes = np.atleast_1d(axes)
    for ax, (i, j) in zip(axes, pairs):
        for model in MODELS:
            m = (data["model"] == model).to_numpy()
            ax.scatter(th[m, i], th[m, j], s=10, alpha=0.65, color=MODEL_COLORS[model], label=model,
                       edgecolors="white", linewidths=0.3)
        ax.set_xlabel(params[i])
        ax.set_ylabel(params[j])
        if th[:, j].max() / max(np.percentile(th[:, j], 50), 1e-12) > 50:
            ax.set_yscale("symlog", linthresh=1e-2)
        if th[:, i].max() / max(np.percentile(th[:, i], 50), 1e-12) > 50:
            ax.set_xscale("symlog", linthresh=1e-2)
    axes[0].legend(loc="best", markerscale=1.5)
    fig.tight_layout()
    savefig(fig, out, "fig_parameters")


def fig_mean_profiles(weights, assets, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for model in MODELS:
        W = weights.loc[weights["model"] == model, assets].to_numpy(float)
        prof = np.sort(W, axis=1)[:, ::-1].mean(axis=0)
        ax.plot(np.arange(1, len(prof) + 1), prof, "-o", ms=3, lw=1.6, color=MODEL_COLORS[model], label=model)
    ax.axhline(1 / len(assets), color="#888888", lw=1, ls="--")
    ax.text(len(assets), 1 / len(assets) + 0.004, "1/n", ha="right", va="bottom", color="#666666")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(T["rank"])
    ax.set_ylabel(T["mean_w"])
    ax.legend()
    savefig(fig, out, "fig_mean_profiles")


# ---------------------------------------------------------------- extension
def constant_correlation(S: np.ndarray) -> np.ndarray:
    vol = np.sqrt(np.diag(S))
    C = S / np.outer(vol, vol)
    n = len(vol)
    rho = (C.sum() - n) / (n * (n - 1))
    out = rho * np.outer(vol, vol)
    np.fill_diagonal(out, vol ** 2)
    return out


def extension_structured_gmv(returns, windows, law, out) -> pd.DataFrame:
    """Course chapter 10: does a better covariance estimator change the GMV weight geometry?"""
    R = returns.to_numpy()
    rows = []
    for q, w in enumerate(windows):
        X = R[w]
        estimators = {
            "Empirique": np.cov(X, rowvar=False),
            "Ledoit-Wolf": LedoitWolf().fit(X).covariance_ * len(X) / (len(X) - 1),
            "Corr. constante": constant_correlation(np.cov(X, rowvar=False)),
        }
        for name, S in estimators.items():
            x = gmv(S)
            fit = fit_law(law, x)
            # out-of-sample volatility over the next `step` days (portfolio held, as in the course)
            nxt = R[w.stop: w.stop + 20]
            rows.append({"window": q, "estimator": name, "n_active": int((x > 1e-6).sum()), "max_w": x.max(),
                         "eff_n": 1 / np.sum(x ** 2), "oos_vol": np.std(nxt @ x, ddof=1) * np.sqrt(252),
                         **dict(zip(LAWS[law].params, fit.theta)), "rmse": fit.rmse})
    df = pd.DataFrame(rows)
    scale = LAWS[law].params[0]  # the scale parameter is not comparable across fits
    summary = df.drop(columns=["window", scale]).groupby("estimator").median()
    summary["oos_vol"] = df.groupby("estimator")["oos_vol"].apply(lambda v: np.sqrt(np.mean(v ** 2)))
    summary.to_csv(out / "extension_gmv_estimators.csv")
    return summary


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="sp500", choices=["sp500", "yahoo"])
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--reuse", action="store_true", help="reuse weights.csv and fits.csv from a previous run")
    args = ap.parse_args()

    out = Path(args.out) / args.source
    figs, tabs = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prices = load_prices(args.source, args.start, args.end)
    returns = linear_returns(prices)
    assets = list(returns.columns)
    windows = rolling_windows(len(returns), args.window, args.step)
    Q, n = len(windows), len(assets)
    print(f"{n} assets, {len(returns)} daily returns, {Q} windows "
          f"({returns.index[0].date()} -> {returns.index[-1].date()})")

    if args.reuse and (out / "fits.csv").exists():
        weights = pd.read_csv(out / "weights.csv")
        fits = pd.read_csv(out / "fits.csv")
        fits["theta"] = fits["theta"].apply(lambda t: np.array(json.loads(t)))
    else:
        # 1-2. optimal weights of the 4 models in every window
        weights = compute_weights(returns, windows)
        weights.to_csv(out / "weights.csv", index=False)
        print(f"[{time.time() - t0:5.0f}s] portfolios done")

        # 3. rank-size fits
        fits = compute_fits(weights, assets)
        fits.assign(theta=fits["theta"].apply(lambda t: json.dumps(list(map(float, t))))).to_csv(out / "fits.csv", index=False)
        print(f"[{time.time() - t0:5.0f}s] rank-size fits done")

    # 4. goodness of fit + stochastic-dominance selection (pooled over the 4 models)
    tables = gof_tables(fits, tabs)
    errors = {law: fits.loc[fits["law"] == law, "rmse"].to_numpy() for law in LAW_NAMES}
    best, dmat = select_law(errors)
    dmat.to_csv(tabs / "dominance_matrix.csv")
    for m, t in tables.items():
        to_latex(t, tabs / f"gof_{m}.tex", "{:.2f}" if m == "aic" else "{:.4f}")
    to_latex(dmat, tabs / "dominance_matrix.tex", "{:.4f}")
    per_model = {}
    for model in MODELS:
        sub = fits[fits["model"] == model]
        per_model[model] = select_law({law: sub.loc[sub["law"] == law, "rmse"].to_numpy() for law in LAW_NAMES})[0]
    print(f"selected law (pooled): {best}; per model: {per_model}")

    # concentration statistics per model (course: long-only constraints are often binding)
    W = weights.set_index("model")[assets]
    conc = pd.DataFrame({
        "actifs actifs": (W > 1e-6).sum(axis=1).groupby(level=0).mean(),
        "poids max": W.max(axis=1).groupby(level=0).mean(),
        "N effectif (1/HHI)": (1 / (W ** 2).sum(axis=1)).groupby(level=0).mean(),
    }).loc[MODELS]
    conc.to_csv(tabs / "concentration.csv")
    to_latex(conc, tabs / "concentration.tex", "{:.2f}")

    # figures
    q_example = Q // 2
    global T
    for lang in ["fr", "en"]:  # figures in French (figures/) and English (figures/en/)
        T = LABELS[lang]
        fdir = figs if lang == "fr" else figs / "en"
        fdir.mkdir(exist_ok=True)
        fig_example_fits(weights, fits, assets, best, q_example, fdir)
        fig_cvar_profiles(fits, fdir)
        fig_parameters(fits, best, fdir)
        fig_mean_profiles(weights, assets, fdir)

    # 5. reverse engineering
    h = classify.embargo(args.window, args.step)
    res = {}
    for task in ["strategy", "model"]:
        cv = classify.blocked_cv(fits, Q, h, task)
        wf = classify.walk_forward(fits, Q, h, task)
        ho = classify.random_holdout(fits, best, task)
        res[task] = {"blocked": cv, "walk_forward": wf, "holdout": ho}
        for lang in ["fr", "en"]:
            T = LABELS[lang]
            fig_confusion(cv["confusion"], T[task], figs if lang == "fr" else figs / "en", f"confusion_{task}")
        T = LABELS["fr"]
        cv["confusion"].to_csv(tabs / f"confusion_{task}.csv")
        print(f"[{time.time() - t0:5.0f}s] {task:8s} blocked CV acc = {cv['mean']:.3f} "
              f"(CI {cv['ci'][0]:.3f}-{cv['ci'][1]:.3f}), walk-forward = {wf['mean']:.3f}, holdout = {ho:.3f}")
    acc_table = pd.DataFrame({
        task: {**{f"Bloc {i + 1}": a * 100 for i, a in enumerate(r["blocked"]["block_accuracy"])},
               "Moyenne": r["blocked"]["mean"] * 100, "Écart-type": r["blocked"]["std"] * 100,
               "IC 95% bas": r["blocked"]["ci"][0] * 100, "IC 95% haut": r["blocked"]["ci"][1] * 100,
               "Walk-forward": r["walk_forward"]["mean"] * 100, "Holdout aléatoire": r["holdout"] * 100,
               "Hasard": 50.0 if task == "strategy" else 25.0}
        for task, r in res.items()}).T
    acc_table.to_csv(tabs / "accuracy.csv")
    to_latex(acc_table, tabs / "accuracy.tex", "{:.1f}")

    # 6. extension (course chapter 10)
    ext = extension_structured_gmv(returns, windows, best, tabs)
    to_latex(ext, tabs / "extension_gmv_estimators.tex", "{:.4f}")
    print(ext.round(4).to_string())

    summary = {
        "source": args.source, "n_assets": n, "n_returns": len(returns), "n_windows": Q,
        "start": str(returns.index[0].date()), "end": str(returns.index[-1].date()),
        "assets": assets, "embargo": h, "selected_law": best, "selected_law_per_model": per_model,
        "example_window": q_example,
        "accuracy": {t: {"blocked_mean": r["blocked"]["mean"], "blocked_ci": list(r["blocked"]["ci"]),
                         "blocks": r["blocked"]["blocks"], "laws_in_training": r["blocked"]["laws"],
                         "walk_forward": r["walk_forward"]["mean"], "holdout": r["holdout"],
                         "recall": r["blocked"]["recall"].to_dict()} for t, r in res.items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"done in {time.time() - t0:.0f}s -> {out}/")


if __name__ == "__main__":
    main()
