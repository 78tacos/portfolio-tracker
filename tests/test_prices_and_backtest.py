"""Unit tests for live price fetching and backtest input validation."""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from portfolio_tracker.backtest import dollar_cost_average, lump_sum
from portfolio_tracker.prices import fetch_live_prices


def test_fetch_live_prices_rejects_empty_symbols() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fetch_live_prices([])


def test_fetch_live_prices_forwards_period(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_download(symbols, *, period, auto_adjust, progress):
        captured["symbols"] = symbols
        captured["period"] = period
        captured["auto_adjust"] = auto_adjust
        captured["progress"] = progress
        idx = pd.to_datetime(["2025-01-02", "2025-01-03"])
        return pd.DataFrame({"Close": [100.0, 102.0]}, index=idx)

    fake_yf = types.SimpleNamespace(download=fake_download)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    result = fetch_live_prices(["VTI"], period="5y")
    assert captured["symbols"] == ["VTI"]
    assert captured["period"] == "5y"
    assert list(result.columns) == ["VTI"]
    assert result.index.name == "date"


def test_backtest_validates_inputs() -> None:
    valid = pd.Series([100.0, 110.0], index=pd.to_datetime(["2025-01-01", "2025-02-01"]))
    empty = pd.Series(dtype=float)
    with_zero = pd.Series([100.0, 0.0])
    with_negative = pd.Series([100.0, -5.0])
    with_nan = pd.Series([100.0, float("nan")])

    for bad_prices in (empty, with_zero, with_negative, with_nan):
        with pytest.raises(ValueError, match="prices"):
            lump_sum(bad_prices, 1000.0)
        with pytest.raises(ValueError, match="prices"):
            dollar_cost_average(bad_prices, 1000.0, periods=2)

    with pytest.raises(ValueError, match="cash"):
        lump_sum(valid, -1.0)
    with pytest.raises(ValueError, match="cash"):
        dollar_cost_average(valid, -1.0, periods=2)
    with pytest.raises(ValueError, match="cash"):
        lump_sum(valid, float("nan"))

    for bad_periods in (0, -3):
        with pytest.raises(ValueError, match="periods"):
            dollar_cost_average(valid, 1000.0, periods=bad_periods)

    # Zero cash is allowed and yields zero wealth.
    assert (lump_sum(valid, 0.0) == 0.0).all()
    assert (dollar_cost_average(valid, 0.0, periods=2) == 0.0).all()
