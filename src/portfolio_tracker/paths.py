"""Paths to bundled sample holdings and prices."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_HOLDINGS = REPO_ROOT / "data" / "sample" / "holdings.csv"
SAMPLE_PRICES = REPO_ROOT / "data" / "sample" / "prices.csv"
CACHE_DIR = REPO_ROOT / "data" / "cache"
