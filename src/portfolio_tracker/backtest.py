"""DCA versus lump-sum backtests (single window and rolling start-date analysis)."""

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


def rolling_dca_vs_lump_sum(
    prices: pd.Series,
    *,
    cash: float = 10_000.0,
    window: int = 90,
    periods: int = 6,
    step: int = 5,
) -> pd.DataFrame:
    """Evaluate DCA vs lump-sum across rolling start windows to measure win rate."""
    _validate_prices_and_cash(prices, cash)
    if window < 2:
        raise ValueError("window must be at least 2")
    if step < 1:
        raise ValueError("step must be at least 1")
    if len(prices) < window:
        window = len(prices)

    rows: list[dict[str, object]] = []
    for start in range(0, len(prices) - window + 1, step):
        sub = prices.iloc[start : start + window]
        comp = compare_dca_and_lump_sum(sub, cash=cash, periods=periods)
        ls_end = float(comp["lump_sum"].iloc[-1])
        dca_end = float(comp["dca"].iloc[-1])
        diff = ls_end - dca_end
        rows.append(
            {
                "start_date": sub.index[0],
                "end_date": sub.index[-1],
                "lump_sum_terminal": round(ls_end, 2),
                "dca_terminal": round(dca_end, 2),
                "lump_sum_advantage": round(diff, 2),
                "winner": "lump_sum" if diff >= 0 else "dca",
            }
        )
    return pd.DataFrame(rows)


def rolling_summary(rolling_df: pd.DataFrame) -> dict[str, float]:
    """Summarize win rates and advantage distribution across rolling windows."""
    if rolling_df.empty:
        return {
            "windows": 0.0,
            "lump_sum_win_rate": 0.0,
            "dca_win_rate": 0.0,
            "mean_lump_sum_advantage": 0.0,
            "median_lump_sum_advantage": 0.0,
        }
    n = float(len(rolling_df))
    ls_wins = float((rolling_df["winner"] == "lump_sum").sum())
    return {
        "windows": n,
        "lump_sum_win_rate": ls_wins / n,
        "dca_win_rate": (n - ls_wins) / n,
        "mean_lump_sum_advantage": float(rolling_df["lump_sum_advantage"].mean()),
        "median_lump_sum_advantage": float(rolling_df["lump_sum_advantage"].median()),
    }
