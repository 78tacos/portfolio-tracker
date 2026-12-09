"""Tests for risk attribution, benchmark metrics, rolling DCA, and rebalancing."""

from __future__ import annotations

import numpy as np
import pytest

from portfolio_tracker.backtest import rolling_dca_vs_lump_sum, rolling_summary
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import (
    annualized_volatility,
    benchmark_comparison,
    calmar_ratio,
    correlation_matrix,
    daily_returns,
    infer_periods_per_year,
    portfolio_value,
    risk_contribution,
    sortino_ratio,
)
from portfolio_tracker.prices import load_price_table
from portfolio_tracker.rebalance import simulate_rebalancing, target_weights_from_holdings


def test_risk_contribution_euler_decomposition_sums_to_portfolio_vol() -> None:
    holdings = load_holdings()
    prices = load_price_table()
    value = portfolio_value(prices, holdings)
    periods = infer_periods_per_year(value.index)

    rc = risk_contribution(prices, holdings, periods=periods)
    assert rc["weight"].sum() == pytest.approx(1.0, abs=1e-6)
    assert rc["pct_risk_contribution"].sum() == pytest.approx(1.0, abs=1e-6)
    assert (rc["component_risk_contribution"] >= 0).all()

    corr = correlation_matrix(prices, holdings)
    assert list(corr.columns) == list(holdings["symbol"])
    assert np.allclose(np.diag(corr.to_numpy()), 1.0)


def test_sortino_calmar_and_benchmark_comparison() -> None:
    holdings = load_holdings()
    prices = load_price_table()
    value = portfolio_value(prices, holdings)
    rets = daily_returns(value)
    periods = infer_periods_per_year(value.index)

    s = sortino_ratio(rets, periods=periods)
    c = calmar_ratio(value, periods=periods)
    assert np.isfinite(s)
    assert np.isfinite(c)
    assert annualized_volatility(rets, periods=periods) > 0

    bench = benchmark_comparison(value, prices["VTI"], periods=periods)
    assert np.isfinite(bench["beta"])
    assert np.isfinite(bench["alpha_annualized"])
    assert bench["tracking_error"] >= 0
    assert -1.0 <= bench["correlation"] <= 1.0


def test_rolling_dca_vs_lump_sum() -> None:
    prices = load_price_table()
    rolling = rolling_dca_vs_lump_sum(prices["VTI"], cash=10_000.0, window=60, periods=6, step=5)
    assert not rolling.empty
    summary = rolling_summary(rolling)
    assert summary["windows"] == float(len(rolling))
    assert summary["lump_sum_win_rate"] + summary["dca_win_rate"] == pytest.approx(1.0)


def test_rebalancing_simulator_tracks_strategies_and_events() -> None:
    holdings = load_holdings()
    prices = load_price_table()
    weights = target_weights_from_holdings(prices, holdings)
    assert sum(weights.values()) == pytest.approx(1.0)

    res = simulate_rebalancing(
        prices,
        weights,
        initial_cash=10_000.0,
        periodic_freq="ME",
        drift_threshold=0.03,
        tx_cost_bps=10.0,
    )
    assert list(res.wealth_paths.columns) == ["buy_and_hold", "periodic_me", "threshold_3pct"]
    assert len(res.summary) == 3
    bh_row = res.summary[res.summary["strategy"] == "buy_and_hold"].iloc[0]
    per_row = res.summary[res.summary["strategy"] == "periodic_me"].iloc[0]
    assert bh_row["rebalances"] == 0
    assert bh_row["total_tx_cost"] == 0.0
    assert per_row["rebalances"] >= 1
    assert not res.events.empty
