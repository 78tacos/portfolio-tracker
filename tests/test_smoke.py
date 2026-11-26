"""Smoke test: sample holdings produce finite risk metrics and a backtest."""

from portfolio_tracker.backtest import compare_dca_and_lump_sum
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import max_drawdown, summarize, total_return
from portfolio_tracker.prices import load_price_table


def test_sample_metrics_and_backtest() -> None:
    holdings = load_holdings()
    prices = load_price_table()
    assert set(holdings["symbol"]) <= set(prices.columns)
    stats = summarize(prices, holdings)
    assert stats["ending_value"] > 0
    assert -1.0 < stats["total_return"] < 5.0
    assert stats["annualized_volatility"] > 0
    assert stats["max_drawdown"] <= 0
    assert 0 < stats["herfindahl_index"] <= 1

    series = prices["VTI"]
    assert total_return(series) == series.iloc[-1] / series.iloc[0] - 1
    assert max_drawdown(series) <= 0

    comparison = compare_dca_and_lump_sum(series, cash=1_000.0, periods=4)
    assert list(comparison.columns) == ["lump_sum", "dca"]
    assert (comparison > 0).all().all()
    # Lump sum is fully invested on day one, so it starts at the cash amount.
    assert abs(comparison["lump_sum"].iloc[0] - 1_000.0) < 1e-6
