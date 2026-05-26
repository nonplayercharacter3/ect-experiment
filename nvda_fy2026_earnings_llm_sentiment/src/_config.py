"""
Centralized config loader for the multi-ticker pipeline.

Reads:
  data/config/earnings_dates.csv
  data/config/benchmarks.json
  data/config/speaker_aliases.json
  data/taxonomies/{TICKER}_topics.json

Every loader returns an in-memory object; nothing here mutates files.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from _paths import (
    benchmarks_json,
    earnings_dates_csv,
    speaker_aliases_json,
    taxonomy_json_for,
)


log = logging.getLogger("ect.config")


# -----------------------------------------------------------------------------
# Earnings dates
# -----------------------------------------------------------------------------

EARNINGS_DATES_COLS = [
    "ticker", "period", "fiscal_year", "fiscal_quarter",
    "earnings_call_date", "earnings_call_time", "timezone",
]


def load_earnings_dates(data_dir: Optional[Path] = None) -> pd.DataFrame:
    path = earnings_dates_csv(data_dir)
    if not path.exists():
        log.warning("earnings_dates.csv not found at %s — returning empty.", path)
        return pd.DataFrame(columns=EARNINGS_DATES_COLS)
    df = pd.read_csv(path, dtype=str).fillna("")
    # Coerce fiscal_year to int when possible.
    if "fiscal_year" in df.columns:
        df["fiscal_year"] = pd.to_numeric(df["fiscal_year"], errors="coerce").astype("Int64")
    return df


def earnings_row_for(
    ticker: str, period: str, data_dir: Optional[Path] = None
) -> dict | None:
    df = load_earnings_dates(data_dir)
    sub = df[(df["ticker"].str.upper() == ticker.upper()) & (df["period"] == period)]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


def append_earnings_row(row: dict, data_dir: Optional[Path] = None) -> None:
    """Append (ticker, period, ...) to earnings_dates.csv if not already there."""
    path = earnings_dates_csv(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_earnings_dates(data_dir)
    key = (str(row.get("ticker", "")).upper(), str(row.get("period", "")))
    have = set(zip(existing["ticker"].str.upper(), existing["period"])) if not existing.empty else set()
    if key in have:
        return
    full = {c: str(row.get(c, "")) for c in EARNINGS_DATES_COLS}
    new_df = pd.concat([existing, pd.DataFrame([full])], ignore_index=True)
    new_df.to_csv(path, index=False)
    log.info("Appended %s/%s to %s", key[0], key[1], path.name)


# -----------------------------------------------------------------------------
# Benchmarks
# -----------------------------------------------------------------------------

def load_benchmarks(data_dir: Optional[Path] = None) -> dict[str, str]:
    path = benchmarks_json(data_dir)
    if not path.exists():
        log.warning("benchmarks.json not found at %s — defaulting to {}.", path)
        return {}
    raw = json.loads(path.read_text())
    return {k.upper(): str(v).upper() for k, v in raw.items() if not k.startswith("_")}


def benchmark_for(ticker: str, data_dir: Optional[Path] = None, default: str = "QQQ") -> str:
    bm = load_benchmarks(data_dir)
    return bm.get(ticker.upper(), default)


# -----------------------------------------------------------------------------
# Speaker aliases
# -----------------------------------------------------------------------------

def load_speaker_aliases(
    ticker: str, data_dir: Optional[Path] = None
) -> dict[str, str]:
    """Merged global + per-ticker speaker alias map (lowercased keys)."""
    path = speaker_aliases_json(data_dir)
    if not path.exists():
        return {}
    blob = json.loads(path.read_text())
    out: dict[str, str] = {}
    for key in ("global", ticker.upper()):
        sub = blob.get(key) or {}
        for k, v in sub.items():
            out[k.lower().strip()] = str(v)
    return out


# -----------------------------------------------------------------------------
# Taxonomy
# -----------------------------------------------------------------------------

UNIVERSAL_TOPICS = [
    "Guidance / Outlook",
    "Margins / Profitability",
    "Capital Allocation",
    "Macro / Demand",
    "Regulation / Geopolitics",
    "Other",
]


def load_taxonomy(ticker: str, data_dir: Optional[Path] = None) -> dict | None:
    path = taxonomy_json_for(ticker, data_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def taxonomy_topic_names(ticker: str, data_dir: Optional[Path] = None) -> list[str]:
    tx = load_taxonomy(ticker, data_dir)
    if not tx:
        return []
    return [t["name"] for t in tx.get("topics", []) if t.get("name")]


def taxonomy_short_turn_keywords(ticker: str, data_dir: Optional[Path] = None) -> list[str]:
    tx = load_taxonomy(ticker, data_dir)
    if not tx:
        return []
    explicit = tx.get("short_turn_keywords")
    if explicit:
        return [str(k).lower() for k in explicit]
    # Fall back: collect example_keywords across all topics.
    kws: list[str] = []
    for t in tx.get("topics", []):
        for k in (t.get("example_keywords") or []):
            kws.append(str(k).lower())
    return kws


def require_taxonomy(ticker: str, data_dir: Optional[Path] = None) -> dict:
    tx = load_taxonomy(ticker, data_dir)
    if tx is None:
        path = taxonomy_json_for(ticker, data_dir)
        raise FileNotFoundError(
            f"No taxonomy found at {path}. "
            f"Run:  python src/discover_topics_for_ticker.py --ticker {ticker.upper()}"
        )
    return tx
