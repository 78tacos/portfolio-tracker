"""Tests for Plotly charts, price caching, CoinGecko fetcher, and CLI."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import pytest

from portfolio_tracker.backtest import compare_dca_and_lump_sum, rolling_dca_vs_lump_sum
from portfolio_tracker.charts import (
    allocation_vs_risk_chart,
    correlation_heatmap,
    dca_vs_lump_sum_chart,
    drawdown_chart,
    equity_curve_chart,
    rebalancing_chart,
    rolling_advantage_histogram,
)
from portfolio_tracker.cli import main as cli_main
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import (
    correlation_matrix,
    portfolio_value,
    risk_contribution,
)
from portfolio_tracker.prices import (
    fetch_coingecko_history,
    fetch_live_prices,
    load_price_table,
)
from portfolio_tracker.rebalance import simulate_rebalancing, target_weights_from_holdings


def test_fetch_live_prices_uses_local_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def fake_download(symbols, *, period, auto_adjust, progress):
        nonlocal calls
        calls += 1
        idx = pd.to_datetime(["2025-01-02", "2025-01-03"])
        return pd.DataFrame({"Close": [100.0, 105.0]}, index=idx)

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))

    first = fetch_live_prices(["VTI"], period="1y", use_cache=True, cache_dir=tmp_path)
    second = fetch_live_prices(["VTI"], period="1y", use_cache=True, cache_dir=tmp_path)
    assert calls == 1
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_fetch_coingecko_history_mocked() -> None:
    def fake_get(url: str, headers: dict[str, str] | None) -> dict[str, Any]:
        assert "bitcoin" in url
        return {
            "prices": [
                [1735689600000, 93000.0],
                [1735776000000, 95500.0],
            ]
        }

    series = fetch_coingecko_history("bitcoin", days=30, http_get=fake_get)
    assert len(series) == 2
    assert series.name == "BITCOIN-USD"
    assert series.iloc[-1] == pytest.approx(95500.0)


def test_all_plotly_charts_and_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    holdings = load_holdings()
    prices = load_price_table()
    value = portfolio_value(prices, holdings)
    risk_df = risk_contribution(prices, holdings)
    corr_df = correlation_matrix(prices, holdings)
    comp = compare_dca_and_lump_sum(prices["VTI"], cash=10_000.0, periods=6)
    rolling = rolling_dca_vs_lump_sum(prices["VTI"], cash=10_000.0, window=60, periods=6, step=5)
    rebal = simulate_rebalancing(prices, target_weights_from_holdings(prices, holdings))

    figs = [
        equity_curve_chart(value, prices["VTI"]),
        drawdown_chart(value, prices["VTI"]),
        allocation_vs_risk_chart(risk_df),
        correlation_heatmap(corr_df),
        dca_vs_lump_sum_chart(comp),
        rolling_advantage_histogram(rolling),
        rebalancing_chart(rebal.wealth_paths),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    cli_main([])
    out = capsys.readouterr().out
    assert "Benchmark Comparison" in out
    assert "Risk Contribution" in out
    assert "Rebalancing Comparison" in out
