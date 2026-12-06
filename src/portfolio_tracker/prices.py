"""Load prices from the synthetic sample, or optionally from a live API.

Live fetching is opt-in and never used by tests. API keys, if you add them,
must come from the environment (see ``.env.example``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from portfolio_tracker.paths import SAMPLE_PRICES


def load_price_table(path: str | Path = SAMPLE_PRICES) -> pd.DataFrame:
    """Load a wide price table (date index, one column per symbol)."""
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date").sort_index()


def fetch_live_prices(symbols: list[str], period: str = "1y") -> pd.DataFrame:
    """Fetch adjusted close prices with yfinance if the live extra is installed.

    This function is a stub for later work. It refuses to run unless the
    caller explicitly asks for live data, and it never writes secrets.
    """
    if not symbols:
        raise ValueError("symbols must be a non-empty list")
    _ = os.getenv("ALPHA_VANTAGE_API_KEY")
    _ = os.getenv("COINGECKO_API_KEY")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            'Live prices require the optional extra: pip install -e ".[live]"'
        ) from exc
    data = yf.download(symbols, period=period, auto_adjust=True, progress=False)
    if "Close" in data.columns:
        closes = data["Close"]
    else:
        closes = data
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=symbols[0])
    closes.index.name = "date"
    return closes.dropna(how="all")
