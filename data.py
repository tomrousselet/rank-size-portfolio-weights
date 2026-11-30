"""Price data.

Two sources:
- "yahoo":   Dow Jones constituents as of December 2023 (the paper's DJI universe),
             downloaded with yfinance. Requires internet access to Yahoo Finance.
- "sp500":   the 20 S&P 500 stocks shipped with the skfolio package (no download needed).
             Useful offline, and it is the universe used for the results in this repository.
"""
from __future__ import annotations

import pandas as pd

# DJIA constituents at the end of December 2023. DOW (listed in 2019) has no
# full 2009-2023 history and is dropped by the completeness filter, which leaves
# 29 stocks, as in Table 2 of the paper.
DJI_DEC_2023 = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "DOW",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WBA", "WMT",
]


def _complete_history(prices: pd.DataFrame) -> pd.DataFrame:
    """Keep only the assets with a full price history, as in the paper (Sect. 4)."""
    prices = prices.sort_index()
    keep = prices.columns[prices.notna().all()]
    return prices[keep]


def load_prices(source: str = "sp500", start: str = "2009-01-01", end: str = "2023-12-31") -> pd.DataFrame:
    """Daily prices adjusted for dividends and splits, one column per asset."""
    if source == "yahoo":
        import yfinance as yf

        raw = yf.download(DJI_DEC_2023, start=start, end=end, auto_adjust=True, progress=False)
        prices = raw["Close"]
        # The paper keeps assets that already trade at the start of the sample.
        prices = prices.loc[:, prices.iloc[:5].notna().all()]
        prices = prices.ffill()
    elif source == "sp500":
        from skfolio.datasets import load_sp500_dataset

        prices = load_sp500_dataset().loc[start:end]
    else:
        raise ValueError(f"unknown source {source!r}")
    return _complete_history(prices)


def linear_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple (linear) returns R_t = P_t / P_{t-1} - 1, as used in the paper."""
    return prices.pct_change().dropna(how="all")


def rolling_windows(n_obs: int, length: int = 250, step: int = 20) -> list[slice]:
    """Estimation windows of `length` returns shifted by `step` days.

    As in the paper, a window is kept only if at least one subsequent block of
    `step` returns remains in the sample (with 3911 returns this gives Q = 183).
    """
    windows = []
    start = 0
    while start + length + step <= n_obs:
        windows.append(slice(start, start + length))
        start += step
    return windows
