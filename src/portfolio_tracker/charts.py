"""Interactive Plotly chart builders for the Portfolio Tracker."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from portfolio_tracker.metrics import drawdown_series

COLORS = {
    "portfolio": "#2563eb",
    "benchmark": "#64748b",
    "drawdown": "#ef4444",
    "weight": "#0ea5e9",
    "risk": "#f97316",
    "lump_sum": "#2563eb",
    "dca": "#10b981",
}

STRATEGY_COLORS = ["#64748b", "#2563eb", "#10b981", "#f59e0b"]


def equity_curve_chart(
    portfolio_val: pd.Series,
    benchmark_prices: pd.Series | None = None,
    *,
    base_amount: float = 10_000.0,
) -> go.Figure:
    """Normalized growth of $10,000 for the portfolio vs optional benchmark."""
    fig = go.Figure()
    norm_port = portfolio_val / float(portfolio_val.iloc[0]) * base_amount
    fig.add_trace(
        go.Scatter(
            name="Portfolio",
            x=norm_port.index,
            y=norm_port.values,
            mode="lines",
            line={"color": COLORS["portfolio"], "width": 3},
            hovertemplate="<b>Portfolio</b><br>%{x|%Y-%m-%d}: $%{y:,.2f}<extra></extra>",
        )
    )
    if benchmark_prices is not None and not benchmark_prices.empty:
        aligned_b = benchmark_prices.reindex(portfolio_val.index).ffill().dropna()
        if not aligned_b.empty:
            norm_b = aligned_b / float(aligned_b.iloc[0]) * base_amount
            b_name = str(benchmark_prices.name or "Benchmark")
            fig.add_trace(
                go.Scatter(
                    name=f"Benchmark ({b_name})",
                    x=norm_b.index,
                    y=norm_b.values,
                    mode="lines",
                    line={"color": COLORS["benchmark"], "width": 2, "dash": "dash"},
                    hovertemplate=(
                        f"<b>{b_name}</b><br>%{{x|%Y-%m-%d}}: $%{{y:,.2f}}<extra></extra>"
                    ),
                )
            )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title=f"Growth of ${base_amount:,.0f}",
        yaxis_tickprefix="$",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=390,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def drawdown_chart(
    portfolio_val: pd.Series,
    benchmark_prices: pd.Series | None = None,
) -> go.Figure:
    """Underwater peak-to-trough drawdown area chart."""
    dd = drawdown_series(portfolio_val) * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Portfolio Drawdown",
            x=dd.index,
            y=dd.values,
            fill="tozeroy",
            mode="lines",
            line={"color": COLORS["drawdown"], "width": 2},
            fillcolor="rgba(239, 68, 68, 0.18)",
            hovertemplate="<b>Portfolio</b><br>%{x|%Y-%m-%d}: %{y:.2f}%<extra></extra>",
        )
    )
    if benchmark_prices is not None and not benchmark_prices.empty:
        aligned_b = benchmark_prices.reindex(portfolio_val.index).ffill().dropna()
        if not aligned_b.empty:
            b_dd = drawdown_series(aligned_b) * 100.0
            b_name = str(benchmark_prices.name or "Benchmark")
            fig.add_trace(
                go.Scatter(
                    name=f"{b_name} Drawdown",
                    x=b_dd.index,
                    y=b_dd.values,
                    mode="lines",
                    line={"color": COLORS["benchmark"], "width": 1.5, "dash": "dot"},
                    hovertemplate=f"<b>{b_name}</b><br>%{{x|%Y-%m-%d}}: %{{y:.2f}}%<extra></extra>",
                )
            )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        yaxis_ticksuffix="%",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=320,
        margin={"l": 40, "r": 20, "t": 35, "b": 40},
    )
    return fig


def allocation_vs_risk_chart(risk_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Capital Weight (%) vs Risk Contribution (%)."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Capital Weight (%)",
            x=risk_df["symbol"],
            y=risk_df["weight"] * 100.0,
            marker_color=COLORS["weight"],
            hovertemplate="<b>%{x}</b><br>Weight: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Risk Contribution (%)",
            x=risk_df["symbol"],
            y=risk_df["pct_risk_contribution"] * 100.0,
            marker_color=COLORS["risk"],
            hovertemplate="<b>%{x}</b><br>Risk Share: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis_title="Holding",
        yaxis_title="Share (%)",
        yaxis_ticksuffix="%",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=360,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Annotated pairwise return correlation heatmap."""
    z = corr_df.to_numpy(dtype=float)
    labels = list(corr_df.columns)
    text = [[f"{val:.2f}" for val in row] for row in z]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=text,
            texttemplate="%{text}",
            hovertemplate="<b>%{y} vs %{x}</b><br>Corr: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=360,
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
    )
    return fig


def dca_vs_lump_sum_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Line chart comparing Lump-Sum and Dollar-Cost-Averaging wealth paths."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Lump Sum",
            x=comparison_df.index,
            y=comparison_df["lump_sum"],
            mode="lines",
            line={"color": COLORS["lump_sum"], "width": 3},
            hovertemplate="<b>Lump Sum</b><br>%{x|%Y-%m-%d}: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Dollar-Cost Averaging",
            x=comparison_df.index,
            y=comparison_df["dca"],
            mode="lines",
            line={"color": COLORS["dca"], "width": 3},
            hovertemplate="<b>DCA</b><br>%{x|%Y-%m-%d}: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Portfolio Value (USD)",
        yaxis_tickprefix="$",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=370,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def rolling_advantage_histogram(rolling_df: pd.DataFrame) -> go.Figure:
    """Histogram of Lump-Sum minus DCA terminal wealth across rolling start dates."""
    fig = go.Figure()
    if not rolling_df.empty:
        fig.add_trace(
            go.Histogram(
                x=rolling_df["lump_sum_advantage"],
                nbinsx=20,
                marker_color=COLORS["portfolio"],
                opacity=0.8,
                hovertemplate="Advantage bin: $%{x:,.0f}<br>Windows: %{y}<extra></extra>",
            )
        )
        fig.add_vline(x=0, line_dash="dash", line_color="#ef4444")
    fig.update_layout(
        xaxis_title="Lump-Sum Advantage over DCA (USD)",
        xaxis_tickprefix="$",
        yaxis_title="Rolling Windows",
        height=340,
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
    )
    return fig


def rebalancing_chart(wealth_paths: pd.DataFrame) -> go.Figure:
    """Line chart comparing Buy-and-Hold, Periodic, and Threshold rebalancing strategies."""
    fig = go.Figure()
    for idx, col in enumerate(wealth_paths.columns):
        fig.add_trace(
            go.Scatter(
                name=col.replace("_", " ").title(),
                x=wealth_paths.index,
                y=wealth_paths[col],
                mode="lines",
                line={"width": 2.5, "color": STRATEGY_COLORS[idx % len(STRATEGY_COLORS)]},
                hovertemplate=f"<b>{col}</b><br>%{{x|%Y-%m-%d}}: $%{{y:,.2f}}<extra></extra>",
            )
        )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Portfolio Value (USD)",
        yaxis_tickprefix="$",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=380,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig
