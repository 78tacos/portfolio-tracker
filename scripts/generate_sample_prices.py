#!/usr/bin/env python3
"""Generate clearly fake daily prices for the sample holdings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "data" / "sample" / "prices.csv"

# Starting levels are rounded, fictional values — not real market quotes.
STARTS = {"AAPL": 180.0, "MSFT": 390.0, "VTI": 240.0, "BTC-USD": 60_000.0}
DRIFTS = {"AAPL": 0.0004, "MSFT": 0.0003, "VTI": 0.00025, "BTC-USD": 0.0006}
VOLS = {"AAPL": 0.012, "MSFT": 0.011, "VTI": 0.008, "BTC-USD": 0.03}


def generate(n_days: int = 90, seed: int = 21) -> pd.DataFrame:
    """Simulate geometric price paths for the sample symbols."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    data = {}
    for symbol, start in STARTS.items():
        shocks = rng.normal(DRIFTS[symbol], VOLS[symbol], size=n_days)
        data[symbol] = start * np.exp(np.cumsum(shocks))
    frame = pd.DataFrame(data, index=dates)
    frame.index.name = "date"
    return frame.reset_index()


def main() -> None:
    frame = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False, float_format="%.4f")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
