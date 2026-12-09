"""Load prices from the synthetic sample, or optionally from live APIs with local caching.

Live fetching is opt-in and never used by tests. API keys, if you add them,
must come from the environment (see ``.env.example``).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from portfolio_tracker.paths import CACHE_DIR, SAMPLE_PRICES


def load_price_table(path: str | Path = SAMPLE_PRICES) -> pd.DataFrame:
    """Load a wide price table (date index, one column per symbol)."""
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date").sort_index()


def _cache_file_for(symbols: list[str], period: str, cache_dir: Path) -> Path:
    key = f"{','.join(sorted(s.upper() for s in symbols))}|{period}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"prices_{digest}.csv"


def _is_cache_fresh(path: Path, max_age_hours: float) -> bool:
    if not path.is_file():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    return age_seconds <= max_age_hours * 3600.0


def fetch_live_prices(
    symbols: list[str],
    period: str = "1y",
    *,
    use_cache: bool = False,
    cache_dir: str | Path = CACHE_DIR,
    max_age_hours: float = 12.0,
) -> pd.DataFrame:
    """Fetch adjusted close prices with yfinance if the live extra is installed.

    When ``use_cache=True``, responses are cached under ``cache_dir`` (gitignored
    ``data/cache/`` by default) so interactive UI reruns avoid repeated API calls.
    """
    if not symbols:
        raise ValueError("symbols must be a non-empty list")

    cache_path = _cache_file_for(symbols, period, Path(cache_dir))
    if use_cache and _is_cache_fresh(cache_path, max_age_hours):
        return load_price_table(cache_path)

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
    cleaned = closes.dropna(how="all")

    if use_cache and not cleaned.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(cache_path)

    return cleaned


def _default_get_json(url: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_coingecko_history(
    coin_id: str,
    *,
    days: int = 365,
    vs_currency: str = "usd",
    http_get: Callable[[str, dict[str, str] | None], dict[str, Any]] | None = None,
) -> pd.Series:
    """Fetch daily crypto closing prices from CoinGecko's market_chart endpoint."""
    if not coin_id.strip():
        raise ValueError("coin_id must not be blank")
    getter = http_get or _default_get_json
    api_key = os.getenv("COINGECKO_API_KEY", "").strip()
    headers = {"x-cg-demo-api-key": api_key} if api_key else {}
    url = (
        f"https://api.coingecko.com/api/v3/coins/{coin_id.strip().lower()}"
        f"/market_chart?vs_currency={vs_currency}&days={int(days)}&interval=daily"
    )
    payload = getter(url, headers)
    pairs = payload.get("prices", [])
    if not pairs:
        return pd.Series(dtype=float, name=coin_id.upper())
    dates = pd.to_datetime([int(p[0]) for p in pairs], unit="ms").normalize()
    values = [float(p[1]) for p in pairs]
    series = pd.Series(values, index=dates, name=f"{coin_id.upper()}-{vs_currency.upper()}")
    series.index.name = "date"
    return series[~series.index.duplicated(keep="last")].sort_index()
