"""CLI: print portfolio metrics and a DCA vs lump-sum comparison on sample data."""

from __future__ import annotations

from portfolio_tracker.backtest import compare_dca_and_lump_sum
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import summarize
from portfolio_tracker.prices import load_price_table


def main() -> None:
    """Run the sample analytics path with bundled synthetic prices."""
    holdings = load_holdings()
    prices = load_price_table()
    stats = summarize(prices, holdings)
    print("Portfolio tracker (scaffold) — synthetic sample prices, not live quotes")
    for key, value in stats.items():
        if key in {"ending_value"}:
            print(f"  {key}: {value:,.2f}")
        else:
            print(f"  {key}: {value:.4f}")

    symbol = holdings["symbol"].iloc[0]
    comparison = compare_dca_and_lump_sum(prices[symbol], cash=10_000.0, periods=6)
    terminal = comparison.iloc[-1]
    print(f"DCA vs lump-sum backtest stub on {symbol} ($10,000, 6 installments):")
    print(f"  lump_sum terminal: {terminal['lump_sum']:,.2f}")
    print(f"  dca terminal:      {terminal['dca']:,.2f}")


if __name__ == "__main__":
    main()
