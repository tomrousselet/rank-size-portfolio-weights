# Rank-size analysis of optimal portfolio weights

A Python replication of

> R. Cerqueti, F. Cesarone, A. Di Paolo, V. Ficcadenti (2026),
> *Rank-size analysis of optimal portfolio weights with a reverse-engineering application*,
> [arXiv:2611.34171](https://arxiv.org/abs/2611.34171) [q-fin.PM].

It follows on from my Portfolio Construction course (long-only global minimum-variance
portfolio, estimation error, weight constraints). The course asks *which* portfolio to hold.
This paper asks *what the optimal weights look like*, and whether the shape of the weights
reveals the rule that produced them.

## What the program does

1. **Rolling windows.** Daily linear returns, windows of 250 days shifted by 20 days.
2. **Four long-only portfolios per window:** Global Minimum-Variance (GMV), minimum-CVaR at 5%
   (Rockafellar-Uryasev linear programme), Risk Parity (equal risk contributions) and the
   Most Diversified Portfolio (maximum diversification ratio).
3. **Rank-size fits.** The weights are sorted in decreasing order and seven laws are fitted by
   nonlinear least squares (trust-region reflective, grid-search start): Exponential, Power,
   Shifted Power, DGBD, Zipf-Mandelbrot, cubic Polynomial and Universal law.
4. **Model selection.** R², RMSE, MAE and AIC, then Cumulative Second-order ε-Stochastic
   Dominance on the whole RMSE distribution (signed dominance index of Eq. 20).
5. **Reverse engineering.** A Random Forest (500 trees) takes the parameters of the selected law
   and predicts the generating model (4 classes) or strategy (min-risk vs risk-diversification).
   It is evaluated by blocked cross-validation with a 12-window embargo, plus walk-forward
   and random-holdout checks.
6. **Extension (course chapter on parameter estimation).** The GMV is recomputed with the sample,
   Ledoit-Wolf and constant-correlation covariance matrices, to see how the estimator changes
   the shape of the weights.

## Results (20 S&P 500 stocks, Jan 2009 - Dec 2022, 163 windows)

| | This replication | Paper (FTSE 250) |
|---|---|---|
| Law selected by stochastic dominance | **DGBD** | ZML (DGBD for the Dow Jones) |
| Strategy accuracy, blocked CV (chance 50%) | **80.8%** [76.4, 85.2] | 88.9% [83.3, 94.5] |
| Model accuracy, blocked CV (chance 25%) | **60.6%** [53.3, 67.9] | 65.4% [60.0, 70.8] |
| Model accuracy, walk-forward | 64.9% | 63.8% |
| Recall RP / MDP / CVaR / GMV | 100% / 67% / 55% / 21% | 95% / 82% / 50% / 34% |

The paper's main qualitative findings hold: Risk Parity is almost always recognised, and most
mistakes are GMV vs minimum-CVaR, the two minimum-risk models.

![Fits](results/sp500/figures/fig1_example_fits.png)
![Average sorted weights](results/sp500/figures/fig_mean_profiles.png)

## Usage

```bash
pip install -r requirements.txt
python main.py                  # 20 S&P 500 stocks shipped with skfolio (offline), ~6 minutes
python main.py --source yahoo   # Dow Jones constituents (Dec 2023) via yfinance, 2009-2023
python main.py --reuse          # recompute tables/figures from saved weights and fits
```

Outputs are written to `results/<source>/` (CSV and LaTeX tables, PDF and PNG figures in French and in `figures/en/`,
`summary.json`).

## Project structure

```
main.py              pipeline: data -> portfolios -> fits -> selection -> classification -> extension
src/data.py          prices (yfinance or skfolio), linear returns, rolling windows
src/portfolios.py    GMV, min-CVaR, Risk Parity, Most Diversified Portfolio (long-only)
src/ranksize.py      the 7 rank-size laws, grid search + TRR calibration, goodness of fit
src/dominance.py     CVaR profiles of the errors, signed dominance index, law selection
src/classify.py      Random Forest, blocked CV with embargo, walk-forward, random holdout
report/              PDF write-up in French (rapport.pdf) and English (report_en.pdf)
```

## Differences from the paper

- **Data.** The paper uses LSEG/Refinitiv prices for four indices. Here the default universe is
  the 20 S&P 500 stocks bundled with `skfolio`. `--source yahoo` rebuilds the paper's Dow Jones
  universe from Yahoo Finance; it uses trading days only, while the paper forward-fills
  prices on every weekday.
- **Risk Parity and MDP** are solved through their convex reformulations (Spinu 2013 for RP; the
  QP of Choueifaty et al. 2013 for MDP), which give the same portfolios as the paper's problems
  (7) and (9).
- **Random Forest.** scikit-learn uses the Gini criterion; the paper uses MATLAB's curvature test.
- **Zipf-Mandelbrot** often drifts to its exponential limit (η and λ very large), so its
  parameters are poorly identified. This may be why DGBD wins on this small universe.

## Licence

MIT.
