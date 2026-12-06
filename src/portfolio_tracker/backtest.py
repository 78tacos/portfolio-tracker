"""DCA versus lump-sum backtest stub on a single price series."""

from __future__ import annotations

import pandas as pd


def _validate_prices_and_cash(prices: pd.Series, cash: float) -> None:
    if prices.empty:
        raise ValueError("prices must not be empty")
    if prices.isna().any() or not (prices > 0).all():
        raise ValueError("prices must contain only positive, non-null values")
    if pd.isna(cash) or cash < 0:
        raise ValueError("cash must be non-negative")


def lump_sum(prices: pd.Series, cash: float) -> pd.Series:
    """Invest all cash at the first price and hold."""
    _validate_prices_and_cash(prices, cash)
    shares = cash / float(prices.iloc[0])
    return (shares * prices).rename("lump_sum")


def dollar_cost_average(prices: pd.Series, cash: float, periods: int = 12) -> pd.Series:
    """Split cash into ``periods`` equal buys on an even schedule, then hold.

    If the series is shorter than ``periods``, one buy is made on every
    available observation instead.
    """
    _validate_prices_and_cash(prices, cash)
    if periods < 1:
        raise ValueError("periods must be at least 1")
    n = min(periods, len(prices))
    installment = cash / n
    buy_idx = [int(round(i * (len(prices) - 1) / (n - 1))) for i in range(n)] if n > 1 else [0]
    shares = 0.0
    values: list[float] = []
    buy_set = set(buy_idx)
    buys_done = 0
    for i, price in enumerate(prices):
        if i in buy_set and buys_done < n:
            shares += installment / float(price)
            buys_done += 1
        values.append(shares * float(price) + installment * (n - buys_done))
    return pd.Series(values, index=prices.index, name="dca")


def compare_dca_and_lump_sum(
    prices: pd.Series, cash: float = 10_000.0, periods: int = 12
) -> pd.DataFrame:
    """Return both wealth paths and their terminal values for a quick comparison."""
    lump = lump_sum(prices, cash)
    dca = dollar_cost_average(prices, cash, periods=periods)
    return pd.concat([lump, dca], axis=1)
