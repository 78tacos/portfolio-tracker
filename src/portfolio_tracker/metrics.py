"""Portfolio returns, volatility, drawdown, risk attribution, and benchmark metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.0
DAYS_PER_YEAR = 365.25


def _aligned_prices_and_quantities(
    prices: pd.DataFrame, holdings: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate holdings, sort & forward-fill held prices, and drop incomplete leading rows."""
    if holdings.empty:
        raise ValueError("Holdings table is empty.")
    missing = set(holdings["symbol"]) - set(prices.columns)
    if missing:
        raise ValueError(f"No prices for holdings: {sorted(missing)}")
    weights_qty = holdings.groupby("symbol", sort=False)["quantity"].sum()
    aligned = prices.loc[:, weights_qty.index].sort_index().ffill().dropna(how="any")
    if aligned.empty:
        raise ValueError("No dates have complete prices for all held symbols.")
    return aligned, weights_qty


def infer_periods_per_year(index: pd.Index) -> float:
    """Estimate annualization periods per year from a price or return series index.

    Distinguishes 252-day trading calendars from 365-day calendars (such as
    crypto or mixed equity/crypto portfolios that include weekends), as well
    as weekly, monthly, and quarterly series. Falls back to 252 for
    non-datetime or single-observation indexes.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return TRADING_DAYS_PER_YEAR

    ordered = index.sort_values()
    deltas = ordered.to_series().diff().dropna().dt.total_seconds() / 86400.0
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return TRADING_DAYS_PER_YEAR

    median_days = float(deltas.median())
    if median_days <= 1.5:
        has_weekends = bool((ordered.day_of_week >= 5).any())
        return CALENDAR_DAYS_PER_YEAR if has_weekends else TRADING_DAYS_PER_YEAR
    if 5.5 <= median_days <= 8.5:
        return 52.0
    if 27.0 <= median_days <= 32.0:
        return 12.0
    if 85.0 <= median_days <= 95.0:
        return 4.0
    return DAYS_PER_YEAR / median_days


def portfolio_value(prices: pd.DataFrame, holdings: pd.DataFrame) -> pd.Series:
    """Mark holdings to the price table and return a daily portfolio value series.

    Prices are sorted by index and forward-filled so non-trading days on
    mixed calendars (e.g., equities on weekends/holidays alongside 24/7
    crypto) carry forward the last known close rather than being valued at 0.
    Leading rows before every held symbol has an initial price are dropped.
    """
    aligned, weights_qty = _aligned_prices_and_quantities(prices, holdings)
    valued = aligned.mul(weights_qty, axis=1)
    return valued.sum(axis=1, min_count=len(weights_qty)).rename("value")


def daily_returns(value: pd.Series) -> pd.Series:
    """Simple daily percentage returns."""
    return value.pct_change(fill_method=None).dropna()


def annualized_volatility(returns: pd.Series, periods: float | None = None) -> float:
    """Annualize the standard deviation of periodic returns."""
    ann_periods = infer_periods_per_year(returns.index) if periods is None else float(periods)
    return float(returns.std(ddof=1) * np.sqrt(ann_periods))


def total_return(value: pd.Series) -> float:
    """End-over-start total return."""
    if value.empty or value.iloc[0] == 0:
        raise ValueError("Value series is empty or starts at zero.")
    return float(value.iloc[-1] / value.iloc[0] - 1.0)


def drawdown_series(value: pd.Series) -> pd.Series:
    """Return the underwater peak-to-trough drawdown series (<= 0)."""
    running_max = value.cummax()
    return (value / running_max - 1.0).rename("drawdown")


def max_drawdown(value: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative number)."""
    return float(drawdown_series(value).min())


def sharpe_ratio(
    returns: pd.Series, *, rf_daily: float = 0.0, periods: float | None = None
) -> float:
    """Annualized Sharpe ratio with a constant daily risk-free rate."""
    ann_periods = infer_periods_per_year(returns.index) if periods is None else float(periods)
    excess = returns - rf_daily
    denom = excess.std(ddof=1)
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return float(np.sqrt(ann_periods) * excess.mean() / denom)


def sortino_ratio(
    returns: pd.Series, *, rf_daily: float = 0.0, periods: float | None = None
) -> float:
    """Annualized Sortino ratio using downside deviation below rf_daily."""
    ann_periods = infer_periods_per_year(returns.index) if periods is None else float(periods)
    excess = returns - rf_daily
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    if downside_dev == 0.0 or np.isnan(downside_dev):
        return float("nan")
    return float(np.sqrt(ann_periods) * excess.mean() / downside_dev)


def calmar_ratio(value: pd.Series, periods: float | None = None) -> float:
    """Annualized return divided by absolute maximum drawdown."""
    mdd = abs(max_drawdown(value))
    if mdd == 0.0 or len(value) < 2:
        return float("nan")
    ann_periods = infer_periods_per_year(value.index) if periods is None else float(periods)
    years = (len(value) - 1) / ann_periods
    if years <= 0:
        return float("nan")
    cagr = (float(value.iloc[-1]) / float(value.iloc[0])) ** (1.0 / years) - 1.0
    return float(cagr / mdd)


def correlation_matrix(prices: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """Return the pairwise return correlation matrix across held symbols."""
    aligned, _ = _aligned_prices_and_quantities(prices, holdings)
    return aligned.pct_change(fill_method=None).dropna().corr()


def diversification(prices: pd.DataFrame, holdings: pd.DataFrame) -> dict[str, float]:
    """Weight concentration (HHI) and mean pairwise return correlation."""
    aligned, weights_qty = _aligned_prices_and_quantities(prices, holdings)
    value_by_asset = aligned.mul(weights_qty, axis=1)
    latest = value_by_asset.iloc[-1]
    total_latest = latest.sum()
    if total_latest == 0 or np.isnan(total_latest):
        raise ValueError("Latest portfolio value is zero or NaN.")
    weights = latest / total_latest
    herfindahl = float((weights**2).sum())
    corr = aligned.pct_change(fill_method=None).dropna().corr()
    if corr.shape[0] > 1:
        mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
        upper = corr.to_numpy()[mask]
        valid = upper[~np.isnan(upper)]
        mean_corr = float(valid.mean()) if valid.size else float("nan")
    else:
        mean_corr = 1.0
    return {
        "herfindahl_index": herfindahl,
        "effective_n": float(1.0 / herfindahl) if herfindahl else float("nan"),
        "mean_pairwise_correlation": mean_corr,
    }


def risk_contribution(
    prices: pd.DataFrame,
    holdings: pd.DataFrame,
    *,
    periods: float | None = None,
) -> pd.DataFrame:
    """Euler decomposition of annualized portfolio volatility into per-asset contributions.

    Returns a DataFrame with columns:
    ``symbol``, ``weight``, ``marginal_risk_contribution``,
    ``component_risk_contribution``, and ``pct_risk_contribution``.
    """
    aligned, weights_qty = _aligned_prices_and_quantities(prices, holdings)
    latest_vals = aligned.iloc[-1].mul(weights_qty)
    total_val = float(latest_vals.sum())
    if total_val == 0.0 or np.isnan(total_val):
        raise ValueError("Latest portfolio value is zero or NaN.")
    weights = (latest_vals / total_val).to_numpy(dtype=float)

    rets = aligned.pct_change(fill_method=None).dropna()
    ann_periods = infer_periods_per_year(aligned.index) if periods is None else float(periods)
    cov = rets.cov().to_numpy(dtype=float) * ann_periods

    port_var = float(weights @ cov @ weights)
    port_vol = float(np.sqrt(max(port_var, 0.0)))
    if port_vol == 0.0 or np.isnan(port_vol):
        mrc = np.zeros_like(weights)
        crc = np.zeros_like(weights)
        pct = np.zeros_like(weights)
    else:
        mrc = (cov @ weights) / port_vol
        crc = weights * mrc
        pct = crc / port_vol

    return pd.DataFrame(
        {
            "symbol": list(weights_qty.index),
            "weight": weights,
            "marginal_risk_contribution": mrc,
            "component_risk_contribution": crc,
            "pct_risk_contribution": pct,
        }
    ).sort_values("pct_risk_contribution", ascending=False).reset_index(drop=True)


def benchmark_comparison(
    portfolio_val: pd.Series,
    benchmark_prices: pd.Series,
    *,
    rf_daily: float = 0.0,
    periods: float | None = None,
) -> dict[str, float]:
    """Compare portfolio performance against a benchmark series (beta, alpha, tracking error)."""
    joined = pd.concat(
        [portfolio_val.rename("portfolio"), benchmark_prices.rename("benchmark")],
        axis=1,
    ).ffill().dropna()
    if len(joined) < 3:
        raise ValueError("At least 3 overlapping observations are required for benchmark metrics.")

    ann_periods = infer_periods_per_year(joined.index) if periods is None else float(periods)
    rets = joined.pct_change(fill_method=None).dropna()
    p_ret = rets["portfolio"] - rf_daily
    b_ret = rets["benchmark"] - rf_daily

    b_var = float(b_ret.var(ddof=1))
    cov_pb = float(p_ret.cov(b_ret))
    beta = cov_pb / b_var if b_var > 0 else float("nan")
    alpha_daily = float(p_ret.mean() - beta * b_ret.mean()) if not np.isnan(beta) else float("nan")
    alpha_annualized = alpha_daily * ann_periods if not np.isnan(alpha_daily) else float("nan")

    active = rets["portfolio"] - rets["benchmark"]
    tracking_error = float(active.std(ddof=1) * np.sqrt(ann_periods))
    info_ratio = (
        float(active.mean() * ann_periods / tracking_error)
        if tracking_error > 0
        else float("nan")
    )

    p_total = total_return(joined["portfolio"])
    b_total = total_return(joined["benchmark"])
    corr = float(rets["portfolio"].corr(rets["benchmark"]))

    return {
        "beta": beta,
        "alpha_annualized": alpha_annualized,
        "tracking_error": tracking_error,
        "information_ratio": info_ratio,
        "correlation": corr,
        "portfolio_total_return": p_total,
        "benchmark_total_return": b_total,
        "excess_total_return": p_total - b_total,
    }


def summarize(prices: pd.DataFrame, holdings: pd.DataFrame) -> dict[str, float]:
    """Compute the headline portfolio metrics."""
    value = portfolio_value(prices, holdings)
    returns = daily_returns(value)
    periods = infer_periods_per_year(value.index)
    stats = {
        "ending_value": float(value.iloc[-1]),
        "total_return": total_return(value),
        "annualized_volatility": annualized_volatility(returns, periods=periods),
        "max_drawdown": max_drawdown(value),
        "sharpe_ratio": sharpe_ratio(returns, periods=periods),
    }
    stats.update(diversification(prices, holdings))
    return stats
