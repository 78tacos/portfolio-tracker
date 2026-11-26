"""Load a simple holdings list (symbol, quantity, asset class)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from portfolio_tracker.paths import SAMPLE_HOLDINGS


def load_holdings(path: str | Path = SAMPLE_HOLDINGS) -> pd.DataFrame:
    """Return holdings with symbol, quantity, and asset_class columns."""
    frame = pd.read_csv(path)
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    required = {"symbol", "quantity", "asset_class"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"holdings CSV missing columns: {sorted(missing)}")
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="raise")
    return frame.loc[:, ["symbol", "quantity", "asset_class"]]
