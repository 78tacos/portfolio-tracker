"""Interactive Streamlit dashboard for the Portfolio Tracker.

Run with:

    streamlit run src/portfolio_tracker/app.py
"""

from __future__ import annotations

import io

import streamlit as st

from portfolio_tracker.backtest import (
    compare_dca_and_lump_sum,
    rolling_dca_vs_lump_sum,
    rolling_summary,
)
from portfolio_tracker.charts import (
    allocation_vs_risk_chart,
    correlation_heatmap,
    dca_vs_lump_sum_chart,
    drawdown_chart,
    equity_curve_chart,
    rebalancing_chart,
    rolling_advantage_histogram,
)
from portfolio_tracker.holdings import load_holdings
from portfolio_tracker.metrics import (
    benchmark_comparison,
    calmar_ratio,
    correlation_matrix,
    daily_returns,
    infer_periods_per_year,
    portfolio_value,
    risk_contribution,
    sortino_ratio,
    summarize,
)
from portfolio_tracker.prices import fetch_live_prices, load_price_table
from portfolio_tracker.rebalance import simulate_rebalancing, target_weights_from_holdings


def main() -> None:
    """Render the interactive Portfolio Tracker dashboard."""
    st.set_page_config(page_title="Portfolio Tracker", layout="wide")
    st.title("Stock & Crypto Portfolio Tracker")
    st.caption(
        "Risk attribution, benchmark alpha/beta, rebalancing calendar simulation, and rolling "
        "DCA vs. lump-sum backtests — runs offline on synthetic prices by default."
    )

    with st.sidebar:
        st.header("Data Source")
        mode = st.radio(
            "Price source",
            options=["Bundled Synthetic Sample", "Live Quotes (yfinance)"],
            index=0,
        )
        uploaded_holdings = st.file_uploader("Upload Holdings CSV (optional)", type=["csv"])
        live_period = "1y"
        if mode == "Live Quotes (yfinance)":
            live_period = st.selectbox("History window", options=["6mo", "1y", "2y", "5y"], index=1)

    if uploaded_holdings is not None:
        try:
            text = uploaded_holdings.getvalue().decode("utf-8")
            holdings = load_holdings(io.StringIO(text))
        except Exception as exc:
            st.error(f"Could not parse holdings CSV: {exc}")
            return
    else:
        holdings = load_holdings()

    if mode == "Live Quotes (yfinance)":
        try:
            symbols = holdings["symbol"].unique().tolist()
            prices = fetch_live_prices(symbols, period=live_period, use_cache=True)
        except Exception as exc:
            st.error(f"Live fetch unavailable ({exc}). Falling back to bundled sample prices.")
            prices = load_price_table()
    else:
        prices = load_price_table()

    symbols_available = [s for s in holdings["symbol"].unique() if s in prices.columns]
    if not symbols_available:
        st.error("None of the held symbols exist in the loaded price table.")
        return

    with st.sidebar:
        st.divider()
        st.header("Analytics Controls")
        default_bench_idx = symbols_available.index("VTI") if "VTI" in symbols_available else 0
        benchmark_symbol = st.selectbox(
            "Benchmark symbol", options=symbols_available, index=default_bench_idx
        )
        periodic_freq = st.selectbox("Periodic rebalance", options=["QE", "ME"], index=0)
        drift_pct = st.slider("Drift threshold (%)", min_value=2, max_value=15, value=5)
        tx_cost_bps = st.slider("Transaction cost (bps)", min_value=0, max_value=50, value=10)

        st.divider()
        st.header("DCA vs. Lump-Sum")
        dca_symbol = st.selectbox("Backtest asset", options=symbols_available, index=0)
        dca_cash = st.number_input(
            "Investment cash ($)", min_value=500.0, value=10_000.0, step=500.0
        )
        dca_periods = st.slider("DCA installments", min_value=2, max_value=24, value=6)

    value = portfolio_value(prices, holdings)
    rets = daily_returns(value)
    periods = infer_periods_per_year(value.index)
    stats = summarize(prices, holdings)
    sortino = sortino_ratio(rets, periods=periods)
    calmar = calmar_ratio(value, periods=periods)
    bench_series = prices[benchmark_symbol].rename(benchmark_symbol)
    bench_stats = benchmark_comparison(value, bench_series, periods=periods)
    risk_df = risk_contribution(prices, holdings, periods=periods)
    corr_df = correlation_matrix(prices, holdings)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Ending Value", f"${stats['ending_value']:,.2f}")
    c2.metric("Total Return", f"{stats['total_return'] * 100:.2f}%")
    c3.metric("Annualized Vol", f"{stats['annualized_volatility'] * 100:.2f}%")
    c4.metric("Sharpe Ratio", f"{stats['sharpe_ratio']:.2f}")
    c5.metric("Sortino Ratio", f"{sortino:.2f}")
    c6.metric("Max Drawdown", f"{stats['max_drawdown'] * 100:.2f}%")

    tab_overview, tab_risk, tab_rebal, tab_dca = st.tabs(
        [
            "Overview & Benchmark",
            "Risk & Diversification",
            "Rebalancing Simulator",
            "DCA vs. Lump-Sum",
        ]
    )

    with tab_overview:
        st.subheader(f"Portfolio Growth vs. {benchmark_symbol}")
        st.plotly_chart(equity_curve_chart(value, bench_series), width="stretch")

        st.subheader("Underwater Drawdown")
        st.plotly_chart(drawdown_chart(value, bench_series), width="stretch")

        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Beta", f"{bench_stats['beta']:.2f}")
        b2.metric("Annualized Alpha", f"{bench_stats['alpha_annualized'] * 100:+.2f}%")
        b3.metric("Tracking Error", f"{bench_stats['tracking_error'] * 100:.2f}%")
        b4.metric("Information Ratio", f"{bench_stats['information_ratio']:.2f}")
        b5.metric("Calmar Ratio", f"{calmar:.2f}")

    with tab_risk:
        left, right = st.columns(2)
        with left:
            st.subheader("Capital Weight vs. Risk Contribution")
            st.plotly_chart(allocation_vs_risk_chart(risk_df), width="stretch")
        with right:
            st.subheader("Return Correlation Matrix")
            st.plotly_chart(correlation_heatmap(corr_df), width="stretch")

        d1, d2, d3 = st.columns(3)
        d1.metric("Herfindahl Index (HHI)", f"{stats['herfindahl_index']:.3f}")
        d2.metric("Effective N Assets", f"{stats['effective_n']:.2f}")
        d3.metric("Mean Pairwise Corr", f"{stats['mean_pairwise_correlation']:.3f}")
        st.dataframe(risk_df, width="stretch", hide_index=True)

    with tab_rebal:
        target_w = target_weights_from_holdings(prices, holdings)
        rebal = simulate_rebalancing(
            prices,
            target_w,
            initial_cash=float(value.iloc[0]),
            periodic_freq=periodic_freq,
            drift_threshold=drift_pct / 100.0,
            tx_cost_bps=float(tx_cost_bps),
        )
        st.subheader("Rebalancing Strategy Comparison")
        st.plotly_chart(rebalancing_chart(rebal.wealth_paths), width="stretch")
        st.dataframe(rebal.summary, width="stretch", hide_index=True)
        st.subheader("Rebalancing Calendar Events")
        st.dataframe(rebal.events, width="stretch", hide_index=True)

    with tab_dca:
        asset_series = prices[dca_symbol].dropna()
        comp = compare_dca_and_lump_sum(asset_series, cash=float(dca_cash), periods=dca_periods)
        st.subheader(f"Full-Period DCA vs. Lump-Sum ({dca_symbol})")
        st.plotly_chart(dca_vs_lump_sum_chart(comp), width="stretch")

        window_len = min(90, max(10, len(asset_series) // 2))
        rolling = rolling_dca_vs_lump_sum(
            asset_series,
            cash=float(dca_cash),
            window=window_len,
            periods=dca_periods,
            step=5,
        )
        rsum = rolling_summary(rolling)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Rolling Windows", f"{int(rsum['windows'])}")
        r2.metric("Lump-Sum Win Rate", f"{rsum['lump_sum_win_rate'] * 100:.1f}%")
        r3.metric("DCA Win Rate", f"{rsum['dca_win_rate'] * 100:.1f}%")
        r4.metric("Median LS Advantage", f"${rsum['median_lump_sum_advantage']:+,.2f}")

        st.plotly_chart(rolling_advantage_histogram(rolling), width="stretch")
        st.dataframe(rolling, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
