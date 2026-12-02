"""Tests for mixed-calendar price alignment, valuation, diversification, and annualization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_tracker.metrics import (
    annualized_volatility,
    daily_returns,
    diversification,
    infer_periods_per_year,
    max_drawdown,
    portfolio_value,
    sharpe_ratio,
    summarize,
)


def _mixed_holdings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT", "VTI", "BTC-USD"],
            "quantity": [10.0, 5.0, 12.0, 0.05],
            "asset_class": ["equity", "equity", "equity", "crypto"],
        }
    )


def _mixed_calendar_prices(
    start: str = "2025-01-06",
    end: str = "2025-01-26",
    holidays: tuple[str, ...] = ("2025-01-20",),
) -> pd.DataFrame:
    """Build a 365-day calendar where equities are NaN on weekends and holidays."""
    dates = pd.date_range(start=start, end=end, freq="D", name="date")
    holiday_set = set(pd.to_datetime(list(holidays)))
    n = len(dates)
    aapl = np.linspace(180.0, 190.0, n)
    msft = np.linspace(380.0, 400.0, n)
    vti = np.linspace(240.0, 250.0, n)
    btc = np.linspace(60_000.0, 63_000.0, n)

    frame = pd.DataFrame(
        {"AAPL": aapl, "MSFT": msft, "VTI": vti, "BTC-USD": btc},
        index=dates,
    )
    closed = (dates.day_of_week >= 5) | dates.isin(holiday_set)
    frame.loc[closed, ["AAPL", "MSFT", "VTI"]] = np.nan
    return frame


def test_mixed_calendar_forward_fills_weekends_and_holidays() -> None:
    holdings = _mixed_holdings()
    prices = _mixed_calendar_prices(start="2025-01-06", end="2025-01-26")  # ends on Sunday
    value = portfolio_value(prices, holdings)

    assert len(value) == len(prices)
    assert not value.isna().any()

    # On Saturday 2025-01-11, equities carry forward Friday 2025-01-10 closes while BTC is live.
    fri = pd.Timestamp("2025-01-10")
    sat = pd.Timestamp("2025-01-11")
    expected_sat = (
        10.0 * prices.loc[fri, "AAPL"]
        + 5.0 * prices.loc[fri, "MSFT"]
        + 12.0 * prices.loc[fri, "VTI"]
        + 0.05 * prices.loc[sat, "BTC-USD"]
    )
    assert value.loc[sat] == pytest.approx(expected_sat)

    # On holiday Monday 2025-01-20, equities still carry forward Friday 2025-01-17 closes.
    fri_before_holiday = pd.Timestamp("2025-01-17")
    holiday = pd.Timestamp("2025-01-20")
    expected_holiday = (
        10.0 * prices.loc[fri_before_holiday, "AAPL"]
        + 5.0 * prices.loc[fri_before_holiday, "MSFT"]
        + 12.0 * prices.loc[fri_before_holiday, "VTI"]
        + 0.05 * prices.loc[holiday, "BTC-USD"]
    )
    assert value.loc[holiday] == pytest.approx(expected_holiday)

    # Monotonically rising prices must have zero drawdown (no fake weekend crash).
    assert max_drawdown(value) == pytest.approx(0.0)


def test_mixed_calendar_ending_on_weekend_preserves_ending_value_and_diversification() -> None:
    holdings = _mixed_holdings()
    prices = _mixed_calendar_prices(start="2025-01-06", end="2025-01-26")  # 2025-01-26 is Sunday
    stats = summarize(prices, holdings)

    last_fri = pd.Timestamp("2025-01-24")
    last_sun = pd.Timestamp("2025-01-26")
    expected_values = {
        "AAPL": 10.0 * prices.loc[last_fri, "AAPL"],
        "MSFT": 5.0 * prices.loc[last_fri, "MSFT"],
        "VTI": 12.0 * prices.loc[last_fri, "VTI"],
        "BTC-USD": 0.05 * prices.loc[last_sun, "BTC-USD"],
    }
    expected_total = sum(expected_values.values())
    expected_weights = np.array(list(expected_values.values())) / expected_total
    expected_hhi = float((expected_weights**2).sum())

    assert stats["ending_value"] == pytest.approx(expected_total)
    assert stats["total_return"] > 0.0
    assert stats["max_drawdown"] == pytest.approx(0.0)
    assert stats["herfindahl_index"] == pytest.approx(expected_hhi)
    assert stats["effective_n"] == pytest.approx(1.0 / expected_hhi)
    # Without ffill, equities would be $0 on Sunday, yielding HHI=1.0 and effective_n=1.0.
    assert stats["effective_n"] > 3.0


def test_leading_rows_before_all_assets_have_prices_are_dropped() -> None:
    holdings = _mixed_holdings()
    # Starts on Saturday 2025-01-04; equities first have prices on Monday 2025-01-06.
    prices = _mixed_calendar_prices(start="2025-01-04", end="2025-01-12")
    value = portfolio_value(prices, holdings)

    assert value.index[0] == pd.Timestamp("2025-01-06")
    assert len(value) == 7
    assert max_drawdown(value) == pytest.approx(0.0)


def test_unsorted_prices_are_sorted_before_forward_fill() -> None:
    holdings = _mixed_holdings()
    prices = _mixed_calendar_prices(start="2025-01-06", end="2025-01-19")
    reversed_prices = prices.iloc[::-1]

    expected = summarize(prices, holdings)
    actual = summarize(reversed_prices, holdings)
    for key, val in expected.items():
        assert actual[key] == pytest.approx(val)


def test_missing_or_all_nan_prices_and_empty_holdings_raise() -> None:
    holdings = _mixed_holdings()
    prices = _mixed_calendar_prices(start="2025-01-06", end="2025-01-12")

    with pytest.raises(ValueError, match="No prices for holdings"):
        portfolio_value(prices.drop(columns=["AAPL"]), holdings)

    with pytest.raises(ValueError, match="No prices for holdings"):
        diversification(prices.drop(columns=["AAPL"]), holdings)

    all_nan = prices.copy()
    all_nan["AAPL"] = np.nan
    with pytest.raises(ValueError, match="No dates have complete prices"):
        portfolio_value(all_nan, holdings)

    with pytest.raises(ValueError, match="Holdings table is empty"):
        portfolio_value(prices, holdings.iloc[0:0])


def test_infer_periods_per_year_across_frequencies() -> None:
    bday_index = pd.bdate_range("2025-01-02", periods=60)
    # Remove a few US market holidays so pd.infer_freq would return None.
    bday_with_holidays = bday_index.drop([pd.Timestamp("2025-01-20"), pd.Timestamp("2025-02-17")])
    daily_index = pd.date_range("2025-01-01", periods=60, freq="D")
    weekly_index = pd.date_range("2025-01-05", periods=20, freq="W")
    monthly_index = pd.date_range("2024-01-31", periods=12, freq="ME")
    quarterly_index = pd.date_range("2023-03-31", periods=8, freq="QE")

    assert infer_periods_per_year(bday_index) == 252.0
    assert infer_periods_per_year(bday_with_holidays) == 252.0
    assert infer_periods_per_year(daily_index) == 365.0
    assert infer_periods_per_year(weekly_index) == 52.0
    assert infer_periods_per_year(monthly_index) == 12.0
    assert infer_periods_per_year(quarterly_index) == 4.0
    assert infer_periods_per_year(pd.RangeIndex(10)) == 252.0
    assert infer_periods_per_year(pd.DatetimeIndex(["2025-01-02"])) == 252.0


def test_summarize_uses_365_annualization_on_mixed_calendar_and_252_on_business_calendar() -> None:
    holdings = _mixed_holdings()
    mixed_prices = _mixed_calendar_prices(start="2025-01-06", end="2025-02-16")
    # Add non-linear daily variation so volatility and Sharpe are finite and non-zero.
    rng = np.random.default_rng(42)
    mixed_prices["BTC-USD"] = 60_000.0 * np.cumprod(
        1.0 + rng.normal(0.001, 0.02, len(mixed_prices))
    )

    mixed_value = portfolio_value(mixed_prices, holdings)
    mixed_rets = daily_returns(mixed_value)
    mixed_stats = summarize(mixed_prices, holdings)

    assert mixed_stats["annualized_volatility"] == pytest.approx(
        mixed_rets.std(ddof=1) * np.sqrt(365.0)
    )
    assert mixed_stats["sharpe_ratio"] == pytest.approx(
        np.sqrt(365.0) * mixed_rets.mean() / mixed_rets.std(ddof=1)
    )
    # Explicit periods override still works.
    assert annualized_volatility(mixed_rets, periods=252) == pytest.approx(
        mixed_rets.std(ddof=1) * np.sqrt(252.0)
    )
    assert sharpe_ratio(mixed_rets, periods=252) == pytest.approx(
        np.sqrt(252.0) * mixed_rets.mean() / mixed_rets.std(ddof=1)
    )

    # Pure business-day calendar uses 252.
    bday_prices = mixed_prices.dropna(how="any")
    bday_value = portfolio_value(bday_prices, holdings)
    bday_rets = daily_returns(bday_value)
    bday_stats = summarize(bday_prices, holdings)

    assert bday_stats["annualized_volatility"] == pytest.approx(
        bday_rets.std(ddof=1) * np.sqrt(252.0)
    )
    assert bday_stats["sharpe_ratio"] == pytest.approx(
        np.sqrt(252.0) * bday_rets.mean() / bday_rets.std(ddof=1)
    )


def test_single_asset_and_duplicate_holding_rows() -> None:
    prices = _mixed_calendar_prices(start="2025-01-06", end="2025-01-19")
    single = pd.DataFrame({"symbol": ["BTC-USD"], "quantity": [1.0], "asset_class": ["crypto"]})
    div = diversification(prices, single)
    assert div["herfindahl_index"] == pytest.approx(1.0)
    assert div["effective_n"] == pytest.approx(1.0)
    assert div["mean_pairwise_correlation"] == pytest.approx(1.0)

    dup_holdings = pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL", "BTC-USD"],
            "quantity": [4.0, 6.0, 0.05],
            "asset_class": ["equity", "equity", "crypto"],
        }
    )
    combined_holdings = pd.DataFrame(
        {
            "symbol": ["AAPL", "BTC-USD"],
            "quantity": [10.0, 0.05],
            "asset_class": ["equity", "crypto"],
        }
    )
    pd.testing.assert_series_equal(
        portfolio_value(prices, dup_holdings),
        portfolio_value(prices, combined_holdings),
    )
