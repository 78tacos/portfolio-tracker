"""Rebalancing simulator: buy-and-hold vs periodic calendar vs drift-threshold bands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_tracker.metrics import (
    annualized_volatility,
    daily_returns,
    infer_periods_per_year,
    max_drawdown,
    sharpe_ratio,
    total_return,
)


@dataclass
class RebalanceResult:
    """Outputs of a multi-strategy rebalancing simulation."""

    wealth_paths: pd.DataFrame
    events: pd.DataFrame
    summary: pd.DataFrame


def target_weights_from_holdings(prices: pd.DataFrame, holdings: pd.DataFrame) -> dict[str, float]:
    """Derive initial target weights from the first complete date of holdings valuation."""
    qty = holdings.groupby("symbol", sort=False)["quantity"].sum()
    aligned = prices.loc[:, qty.index].sort_index().ffill().dropna(how="any")
    if aligned.empty:
        raise ValueError("No complete price rows to compute target weights.")
    first_vals = aligned.iloc[0].mul(qty)
    total = float(first_vals.sum())
    if total <= 0:
        raise ValueError("Initial portfolio value must be positive.")
    return {sym: float(val / total) for sym, val in first_vals.items()}


def _run_single_strategy(
    aligned: pd.DataFrame,
    target_weights: np.ndarray,
    *,
    initial_cash: float,
    strategy_name: str,
    rebalance_dates: set[pd.Timestamp] | None = None,
    drift_threshold: float | None = None,
    tx_cost_bps: float = 10.0,
) -> tuple[pd.Series, list[dict[str, object]], float, float]:
    cost_rate = tx_cost_bps / 10_000.0
    first_prices = aligned.iloc[0].to_numpy(dtype=float)
    shares = (initial_cash * target_weights) / first_prices

    values: list[float] = []
    events: list[dict[str, object]] = []
    total_turnover = 0.0
    total_tx_cost = 0.0

    for idx, (dt, row) in enumerate(aligned.iterrows()):
        px = row.to_numpy(dtype=float)
        asset_vals = shares * px
        total_val = float(asset_vals.sum())
        cur_weights = asset_vals / total_val if total_val > 0 else target_weights
        max_drift = float(np.max(np.abs(cur_weights - target_weights)))

        should_rebalance = False
        if idx > 0:
            if rebalance_dates is not None and dt in rebalance_dates:
                should_rebalance = True
            elif drift_threshold is not None and max_drift >= drift_threshold:
                should_rebalance = True

        if should_rebalance and total_val > 0:
            desired_vals = total_val * target_weights
            traded_notional = float(np.sum(np.abs(desired_vals - asset_vals))) / 2.0
            turnover = traded_notional / total_val
            tx_cost = traded_notional * cost_rate
            net_val = max(total_val - tx_cost, 0.0)
            shares = (net_val * target_weights) / px
            total_val = net_val
            total_turnover += turnover
            total_tx_cost += tx_cost
            events.append(
                {
                    "date": dt,
                    "strategy": strategy_name,
                    "max_drift": round(max_drift, 4),
                    "turnover": round(turnover, 4),
                    "tx_cost": round(tx_cost, 2),
                }
            )

        values.append(total_val)

    series = pd.Series(values, index=aligned.index, name=strategy_name)
    return series, events, total_turnover, total_tx_cost


def simulate_rebalancing(
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    *,
    initial_cash: float = 10_000.0,
    periodic_freq: str = "QE",
    drift_threshold: float = 0.05,
    tx_cost_bps: float = 10.0,
) -> RebalanceResult:
    """Compare buy-and-hold, periodic calendar rebalancing, and drift-threshold rebalancing."""
    if not target_weights:
        raise ValueError("target_weights must not be empty.")
    symbols = list(target_weights.keys())
    missing = set(symbols) - set(prices.columns)
    if missing:
        raise ValueError(f"Prices missing symbols for rebalancing: {sorted(missing)}")

    raw_w = np.array([float(target_weights[s]) for s in symbols], dtype=float)
    if (raw_w < 0).any() or raw_w.sum() <= 0:
        raise ValueError("target_weights must be non-negative and sum to > 0.")
    norm_w = raw_w / raw_w.sum()

    aligned = prices.loc[:, symbols].sort_index().ffill().dropna(how="any")
    if len(aligned) < 2:
        raise ValueError("At least 2 complete price rows are required for rebalancing.")

    # Map periodic calendar dates (ME / QE) to the last available trading date in each period.
    period_code = "M" if periodic_freq.upper().startswith("M") else "Q"
    period_ends = (
        aligned.index.to_series()
        .groupby(aligned.index.to_period(period_code))
        .last()
        .tolist()
    )
    periodic_dates = set(period_ends)

    bh_series, bh_events, bh_turn, bh_cost = _run_single_strategy(
        aligned,
        norm_w,
        initial_cash=initial_cash,
        strategy_name="buy_and_hold",
        tx_cost_bps=tx_cost_bps,
    )
    per_series, per_events, per_turn, per_cost = _run_single_strategy(
        aligned,
        norm_w,
        initial_cash=initial_cash,
        strategy_name=f"periodic_{periodic_freq.lower()}",
        rebalance_dates=periodic_dates,
        tx_cost_bps=tx_cost_bps,
    )
    thr_series, thr_events, thr_turn, thr_cost = _run_single_strategy(
        aligned,
        norm_w,
        initial_cash=initial_cash,
        strategy_name=f"threshold_{int(round(drift_threshold * 100))}pct",
        drift_threshold=drift_threshold,
        tx_cost_bps=tx_cost_bps,
    )

    wealth_paths = pd.concat([bh_series, per_series, thr_series], axis=1)
    all_events = bh_events + per_events + thr_events
    events_df = (
        pd.DataFrame(all_events).sort_values(["date", "strategy"]).reset_index(drop=True)
        if all_events
        else pd.DataFrame(columns=["date", "strategy", "max_drift", "turnover", "tx_cost"])
    )

    periods = infer_periods_per_year(aligned.index)
    summary_rows = []
    for series, n_events, turnover, cost in (
        (bh_series, len(bh_events), bh_turn, bh_cost),
        (per_series, len(per_events), per_turn, per_cost),
        (thr_series, len(thr_events), thr_turn, thr_cost),
    ):
        rets = daily_returns(series)
        summary_rows.append(
            {
                "strategy": series.name,
                "ending_value": round(float(series.iloc[-1]), 2),
                "total_return": round(total_return(series), 4),
                "annualized_volatility": round(annualized_volatility(rets, periods=periods), 4),
                "max_drawdown": round(max_drawdown(series), 4),
                "sharpe_ratio": round(sharpe_ratio(rets, periods=periods), 4),
                "rebalances": n_events,
                "total_turnover": round(turnover, 4),
                "total_tx_cost": round(cost, 2),
            }
        )

    return RebalanceResult(
        wealth_paths=wealth_paths,
        events=events_df,
        summary=pd.DataFrame(summary_rows),
    )
