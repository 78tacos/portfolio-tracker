"""Portfolio returns, volatility, drawdown, and diversification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_value(prices: pd.DataFrame, holdings: pd.DataFrame) -> pd.Series:
    """Mark holdings to the price table and return a daily portfolio value series."""
    missing = set(holdings["symbol"]) - set(prices.columns)
    if missing:
        raise ValueError(f"No prices for holdings: {sorted(missing)}")
    weights_qty = holdings.set_index("symbol")["quantity"]
    valued = prices.loc[:, weights_qty.index].mul(weights_qty, axis=1)
    return valued.sum(axis=1).rename("value")


def daily_returns(value: pd.Series) -> pd.Series:
    """Simple daily percentage returns."""
    return value.pct_change().dropna()


def annualized_volatility(returns: pd.Series, periods: int = 252) -> float:
    """Annualize the standard deviation of daily returns."""
    return float(returns.std(ddof=1) * np.sqrt(periods))


def total_return(value: pd.Series) -> float:
    """End-over-start total return."""
    if value.empty or value.iloc[0] == 0:
        raise ValueError("Value series is empty or starts at zero.")
    return float(value.iloc[-1] / value.iloc[0] - 1.0)


def max_drawdown(value: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    running_max = value.cummax()
    drawdown = value / running_max - 1.0
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, *, rf_daily: float = 0.0, periods: int = 252) -> float:
    """Annualized Sharpe ratio with a constant daily risk-free rate stub."""
    excess = returns - rf_daily
    denom = excess.std(ddof=1)
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return float(np.sqrt(periods) * excess.mean() / denom)


def diversification(prices: pd.DataFrame, holdings: pd.DataFrame) -> dict[str, float]:
    """Weight concentration (HHI) and mean pairwise return correlation."""
    value_by_asset = prices.loc[:, holdings["symbol"]].mul(
        holdings.set_index("symbol")["quantity"], axis=1
    )
    latest = value_by_asset.iloc[-1]
    weights = latest / latest.sum()
    herfindahl = float((weights**2).sum())
    corr = prices.loc[:, holdings["symbol"]].pct_change().dropna().corr()
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    mean_corr = float(corr.where(mask).stack().mean()) if corr.shape[0] > 1 else 1.0
    return {
        "herfindahl_index": herfindahl,
        "effective_n": float(1.0 / herfindahl) if herfindahl else float("nan"),
        "mean_pairwise_correlation": mean_corr,
    }


def summarize(prices: pd.DataFrame, holdings: pd.DataFrame) -> dict[str, float]:
    """Compute the headline portfolio metrics."""
    value = portfolio_value(prices, holdings)
    returns = daily_returns(value)
    stats = {
        "ending_value": float(value.iloc[-1]),
        "total_return": total_return(value),
        "annualized_volatility": annualized_volatility(returns),
        "max_drawdown": max_drawdown(value),
        "sharpe_ratio": sharpe_ratio(returns),
    }
    stats.update(diversification(prices, holdings))
    return stats
