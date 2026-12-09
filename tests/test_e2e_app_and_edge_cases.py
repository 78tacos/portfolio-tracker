"""End-to-end Streamlit AppTest and edge-case tests for Portfolio Tracker."""

from __future__ import annotations

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from portfolio_tracker.backtest import rolling_dca_vs_lump_sum, rolling_summary
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import benchmark_comparison
from portfolio_tracker.paths import REPO_ROOT
from portfolio_tracker.prices import fetch_coingecko_history, load_price_table
from portfolio_tracker.rebalance import simulate_rebalancing


def test_streamlit_app_end_to_end_and_controls() -> None:
    app_path = REPO_ROOT / "src" / "portfolio_tracker" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=20)
    assert not at.exception
    assert len(at.metric) >= 15

    # Adjust drift threshold slider and rerun
    drift_sliders = [s for s in at.slider if "Drift threshold" in s.label]
    assert len(drift_sliders) == 1
    drift_sliders[0].set_value(8).run(timeout=20)
    assert not at.exception


def test_rebalance_input_validation_errors() -> None:
    prices = load_price_table()
    with pytest.raises(ValueError, match="must not be empty"):
        simulate_rebalancing(prices, {})

    with pytest.raises(ValueError, match="missing symbols"):
        simulate_rebalancing(prices, {"UNKNOWN_TICKER": 1.0})

    with pytest.raises(ValueError, match="non-negative"):
        simulate_rebalancing(prices, {"VTI": -0.5, "AAPL": 0.5})

    with pytest.raises(ValueError, match="At least 2"):
        simulate_rebalancing(prices.iloc[:1], {"VTI": 1.0})


def test_benchmark_and_rolling_dca_edge_cases() -> None:
    short_idx = pd.date_range("2025-01-01", periods=2, freq="D")
    s1 = pd.Series([100.0, 101.0], index=short_idx)
    s2 = pd.Series([50.0, 51.0], index=short_idx)
    with pytest.raises(ValueError, match="At least 3"):
        benchmark_comparison(s1, s2)

    prices = load_price_table()["VTI"]
    with pytest.raises(ValueError, match="window"):
        rolling_dca_vs_lump_sum(prices, window=1)
    with pytest.raises(ValueError, match="step"):
        rolling_dca_vs_lump_sum(prices, step=0)

    # Window larger than series falls back to single full-period window
    single_win = rolling_dca_vs_lump_sum(prices.iloc[:20], window=500, periods=4)
    assert len(single_win) == 1
    empty_sum = rolling_summary(pd.DataFrame())
    assert empty_sum["windows"] == 0.0


def test_holdings_and_coingecko_validation(tmp_path) -> None:
    bad_holdings = tmp_path / "bad.csv"
    bad_holdings.write_text("symbol,quantity\nAAPL,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_holdings(bad_holdings)

    with pytest.raises(ValueError, match="blank"):
        fetch_coingecko_history("   ")

    empty_series = fetch_coingecko_history("bitcoin", http_get=lambda _u, _h: {"prices": []})
    assert empty_series.empty
