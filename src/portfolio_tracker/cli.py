"""CLI: print portfolio risk metrics, attribution, rebalancing, and DCA backtests."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from portfolio_tracker.backtest import (
    compare_dca_and_lump_sum,
    rolling_dca_vs_lump_sum,
    rolling_summary,
)
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import (
    benchmark_comparison,
    calmar_ratio,
    daily_returns,
    infer_periods_per_year,
    portfolio_value,
    risk_contribution,
    sortino_ratio,
    summarize,
)
from portfolio_tracker.paths import SAMPLE_HOLDINGS, SAMPLE_PRICES
from portfolio_tracker.prices import fetch_live_prices, load_price_table
from portfolio_tracker.rebalance import simulate_rebalancing, target_weights_from_holdings


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="portfolio-tracker",
        description="Compute portfolio risk metrics, attribution, rebalancing, and DCA backtests.",
    )
    parser.add_argument("--holdings", type=Path, default=SAMPLE_HOLDINGS, help="Holdings CSV path.")
    parser.add_argument("--prices", type=Path, default=SAMPLE_PRICES, help="Prices CSV path.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch live quotes via yfinance (requires optional [live] extra).",
    )
    parser.add_argument("--period", type=str, default="1y", help="yfinance period when --live.")
    parser.add_argument("--benchmark", type=str, default="VTI", help="Benchmark symbol.")
    parser.add_argument("--rebalance-freq", choices=("ME", "QE"), default="QE")
    parser.add_argument("--drift-threshold", type=float, default=0.05)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the portfolio analytics CLI."""
    args = build_parser().parse_args(argv)
    holdings = load_holdings(args.holdings)
    if args.live:
        prices = fetch_live_prices(
            holdings["symbol"].unique().tolist(), period=args.period, use_cache=True
        )
    else:
        prices = load_price_table(args.prices)

    value = portfolio_value(prices, holdings)
    rets = daily_returns(value)
    periods = infer_periods_per_year(value.index)
    stats = summarize(prices, holdings)

    print("Portfolio Tracker — Risk & Performance Summary")
    for key, val in stats.items():
        if key == "ending_value":
            print(f"  {key}: ${val:,.2f}")
        else:
            print(f"  {key}: {val:.4f}")
    print(f"  sortino_ratio: {sortino_ratio(rets, periods=periods):.4f}")
    print(f"  calmar_ratio:  {calmar_ratio(value, periods=periods):.4f}")

    if args.benchmark in prices.columns:
        bench = benchmark_comparison(value, prices[args.benchmark], periods=periods)
        print(f"\nBenchmark Comparison vs {args.benchmark}")
        for key in ("beta", "alpha_annualized", "tracking_error", "information_ratio"):
            print(f"  {key}: {bench[key]:.4f}")

    print("\nRisk Contribution (Euler Decomposition)")
    print(risk_contribution(prices, holdings, periods=periods).to_string(index=False))

    target_w = target_weights_from_holdings(prices, holdings)
    rebal = simulate_rebalancing(
        prices,
        target_w,
        initial_cash=float(value.iloc[0]),
        periodic_freq=args.rebalance_freq,
        drift_threshold=args.drift_threshold,
    )
    print("\nRebalancing Comparison")
    print(rebal.summary.to_string(index=False))

    symbol = holdings["symbol"].iloc[0]
    comparison = compare_dca_and_lump_sum(prices[symbol], cash=10_000.0, periods=6)
    terminal = comparison.iloc[-1]
    rolling = rolling_dca_vs_lump_sum(prices[symbol], cash=10_000.0, window=60, periods=6, step=5)
    rsum = rolling_summary(rolling)
    print(f"\nDCA vs Lump-Sum on {symbol} ($10,000, 6 installments):")
    print(f"  lump_sum terminal:  ${terminal['lump_sum']:,.2f}")
    print(f"  dca terminal:       ${terminal['dca']:,.2f}")
    print(
        f"  rolling win rate:   lump_sum {rsum['lump_sum_win_rate'] * 100:.1f}% "
        f"({int(rsum['windows'])} windows)"
    )


if __name__ == "__main__":
    main()
