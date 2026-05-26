"""
calculate_post_earnings_returns.py
==================================

Per-ticker, per-benchmark post-earnings return calculator.

For each earnings call in data/per_ticker/{TICKER}/transcripts_clean.parquet
this computes the stock's trading-day returns at 6 horizons
(1, 3, 5, 7, 10, 21 trading days) starting from the appropriate
"event price date":

    * if the call is AFTER market close (>=16:00 ET) -> next trading day
    * if BEFORE market open (<09:30 ET) or during the trading day
      -> same trading day
    * if timing is unknown -> same trading day, flagged timing_unknown

We also fetch the per-ticker benchmark ETF (from data/config/benchmarks.json,
e.g. NVDA -> SOXX, AAPL/MSFT/etc -> QQQ) and compute excess returns at every
horizon.

Price-source fallback chain
---------------------------
1. yfinance (Yahoo Finance API) — first choice.
2. Stooq daily CSV (https://stooq.com/q/d/l/?s={ticker}.us) — used if
   yfinance returns nothing.
3. Cached CSVs at data/cache/{TICKER}.csv — used as a last resort.

Output:
    data/per_ticker/{TICKER}/stock_returns.parquet (+ .csv)
    outputs/per_ticker/{TICKER}/stock_return_summary.csv
"""
from __future__ import annotations

import argparse
import io
import sys
import logging
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs, cache_dir  # noqa: E402
from _config import benchmark_for  # noqa: E402


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("returns")


# The 6 return horizons (in trading days).
HORIZONS = [1, 3, 5, 7, 10, 21]


# -----------------------------------------------------------------------------
# Event-day logic
# -----------------------------------------------------------------------------

def event_price_date(call_date: str, call_time: str | None) -> tuple[pd.Timestamp, bool, bool]:
    d = pd.Timestamp(call_date)
    after_hours = False
    timing_unknown = False

    if not call_time:
        timing_unknown = True
        return d, after_hours, timing_unknown
    try:
        hh, mm = call_time.split(":")
        hour, minute = int(hh), int(mm)
    except Exception:
        timing_unknown = True
        return d, after_hours, timing_unknown

    if hour > 16 or (hour == 16 and minute >= 0):
        after_hours = True
        return d + timedelta(days=1), after_hours, timing_unknown
    if hour < 9 or (hour == 9 and minute < 30):
        return d, after_hours, timing_unknown
    return d, after_hours, timing_unknown


def trading_day_on_or_after(index: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp | None:
    valid = index[index >= pd.Timestamp(ts).normalize()]
    return valid[0] if len(valid) else None


def n_trading_days_after(index: pd.DatetimeIndex, ts: pd.Timestamp, n: int) -> pd.Timestamp | None:
    base = trading_day_on_or_after(index, ts)
    if base is None:
        return None
    pos = index.get_loc(base)
    if pos + n >= len(index):
        return None
    return index[pos + n]


def return_between(prices: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    try:
        return float(prices.loc[end] / prices.loc[start] - 1.0)
    except Exception:
        return None


# -----------------------------------------------------------------------------
# Price loaders — try yfinance, then Stooq, then a local cache CSV.
# -----------------------------------------------------------------------------

def _load_from_yfinance(ticker: str, start: str, end: str) -> pd.Series | None:
    if yf is None:
        return None
    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.index = pd.DatetimeIndex(close.index).normalize()
        log.info("[%s] yfinance OK — %d rows", ticker, len(close))
        return close
    except Exception as exc:
        log.warning("[%s] yfinance failed: %s", ticker, exc)
        return None


def _load_from_stooq(ticker: str, start: str, end: str, cache_path: Path) -> pd.Series | None:
    sym = f"{ticker.lower()}.us"
    d1 = pd.Timestamp(start).strftime("%Y%m%d")
    d2 = pd.Timestamp(end).strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s={sym}&d1={d1}&d2={d2}&i=d"
    try:
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        if not resp.text.strip() or "No data" in resp.text:
            log.warning("[%s] Stooq returned no data (len=%d)", ticker, len(resp.text))
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        if "Date" not in df.columns or "Close" not in df.columns:
            log.warning("[%s] Stooq response missing Date/Close columns", ticker)
            return None
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        close = df.set_index("Date")["Close"].astype(float).sort_index()
        df[["Date", "Close"]].to_csv(cache_path, index=False)
        log.info("[%s] Stooq OK — %d rows, cached to %s", ticker, len(close), cache_path)
        return close
    except Exception as exc:
        log.warning("[%s] Stooq failed: %s", ticker, exc)
        return None


def _load_from_cache(ticker: str, cache_path: Path) -> pd.Series | None:
    if not cache_path.exists():
        return None
    try:
        df = pd.read_csv(cache_path)
        if "Date" not in df.columns or "Close" not in df.columns:
            log.warning("[%s] cache file missing Date/Close columns: %s", ticker, cache_path)
            return None
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        close = df.set_index("Date")["Close"].astype(float).sort_index()
        log.info("[%s] cached CSV OK — %d rows from %s", ticker, len(close), cache_path)
        return close
    except Exception as exc:
        log.warning("[%s] cache load failed: %s", ticker, exc)
        return None


def load_close_series(ticker: str, start: str, end: str, cache_root: Path) -> pd.Series | None:
    cache_path = cache_root / f"{ticker.upper()}.csv"
    for loader_name, fn in [
        ("yfinance", lambda: _load_from_yfinance(ticker, start, end)),
        ("stooq",    lambda: _load_from_stooq(ticker, start, end, cache_path)),
        ("cache",    lambda: _load_from_cache(ticker, cache_path)),
    ]:
        s = fn()
        if s is not None and not s.empty:
            log.info("[%s] using source: %s", ticker, loader_name)
            return s
    log.error("[%s] all price sources failed", ticker)
    return None


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def _all_horizons_present(prev: pd.DataFrame) -> bool:
    """Old cached parquets may only have 1/3/5d columns. Force re-compute if
    any of the new 7/10/21d columns are missing."""
    for h in HORIZONS:
        col = f"return_{h}d"
        if col not in prev.columns:
            return False
        if prev[col].isna().any():
            return False
    return True


def already_cached(clean_df: pd.DataFrame, out_parquet: Path) -> bool:
    if not out_parquet.exists():
        return False
    try:
        prev = pd.read_parquet(out_parquet)
    except Exception:
        return False
    if prev.empty:
        return False
    needed = set(clean_df["period"])
    have = set(prev["period"])
    if not needed.issubset(have):
        return False
    sub = prev[prev["period"].isin(needed)]
    return _all_horizons_present(sub)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--benchmark", default=None,
                    help="Override the benchmark ETF for excess returns. "
                         "Defaults to data/config/benchmarks.json.")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--outputs-dir", default="outputs")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    ticker = args.ticker.upper()
    tp = ensure_ticker_dirs(ticker, data_dir, outputs_dir)
    cache_root = cache_dir(data_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    benchmark = (args.benchmark or benchmark_for(ticker, data_dir)).upper()
    log.info("[%s] benchmark: %s", ticker, benchmark)

    if not tp.transcripts_clean.exists():
        log.error("[%s] Missing %s. Run clean_and_split_transcripts.py first.",
                  ticker, tp.transcripts_clean)
        return 1

    clean = pd.read_parquet(tp.transcripts_clean)
    log.info("[%s] Loaded %d transcripts.", ticker, len(clean))

    out_parquet = tp.stock_returns
    out_csv = tp.stock_returns_csv

    if already_cached(clean, out_parquet):
        prev = pd.read_parquet(out_parquet)
        log.info("[%s] Cache hit — %d rows with all 6 horizons present.",
                 ticker, len(prev))
        print(f"\n================ calculate_post_earnings_returns [{ticker}] summary ================")
        print(f"Returns cached:   {len(prev)}")
        print(f"Benchmark:        {benchmark}")
        print(f"Output:           {out_parquet}")
        return 0

    dates = pd.to_datetime(clean["earnings_call_date"].dropna(), errors="coerce").dropna()
    dates = dates[dates.astype(str) != ""]
    if dates.empty:
        log.error("[%s] No earnings_call_date values found.", ticker)
        return 1

    # Need enough headroom past the latest date to fit a 21-trading-day window
    # (~30 calendar days, with a margin).
    start = (dates.min() - timedelta(days=10)).strftime("%Y-%m-%d")
    end = (dates.max() + timedelta(days=45)).strftime("%Y-%m-%d")
    log.info("[%s] price window: %s to %s", ticker, start, end)

    stock_close = load_close_series(ticker, start, end, cache_root)
    bench_close = load_close_series(benchmark, start, end, cache_root)

    if stock_close is None or bench_close is None:
        log.error("[%s] Could not fetch prices for %s or %s. "
                  "Drop CSVs (Date,Close columns) at:", ticker, ticker, benchmark)
        log.error("  %s", cache_root / f"{ticker}.csv")
        log.error("  %s", cache_root / f"{benchmark}.csv")
        # Write empty parquet so downstream stages don't crash hard.
        cols = ["ticker", "fiscal_year", "fiscal_quarter", "period",
                "earnings_call_date", "earnings_call_time", "timezone",
                "event_price_date", "after_hours_flag", "timing_unknown",
                "benchmark"]
        for h in HORIZONS:
            cols += [f"return_{h}d", f"bench_return_{h}d", f"excess_return_{h}d"]
        pd.DataFrame(columns=cols).to_parquet(out_parquet, index=False)
        pd.DataFrame(columns=cols).to_csv(out_csv, index=False)
        return 1

    rows = []
    for _, r in clean.iterrows():
        cd = r.get("earnings_call_date")
        ct = r.get("earnings_call_time")
        if not cd:
            log.warning("[%s] No date for %s, skipping.", ticker, r.get("period"))
            continue
        target_date, after_hours, timing_unknown = event_price_date(cd, ct)
        event_day = trading_day_on_or_after(stock_close.index, target_date)
        if event_day is None:
            log.warning("[%s] No trading day on/after %s for %s",
                        ticker, target_date, r.get("period"))
            continue

        row: dict = {
            "ticker": r.get("ticker", ticker),
            "fiscal_year": r.get("fiscal_year"),
            "fiscal_quarter": r.get("fiscal_quarter"),
            "period": r.get("period"),
            "earnings_call_date": str(cd),
            "earnings_call_time": ct,
            "timezone": r.get("timezone"),
            "event_price_date": event_day.strftime("%Y-%m-%d"),
            "after_hours_flag": after_hours,
            "timing_unknown": timing_unknown,
            "benchmark": benchmark,
        }

        for h in HORIZONS:
            day_h = n_trading_days_after(stock_close.index, event_day, h)
            stock_r = return_between(stock_close, event_day, day_h) if day_h is not None else None
            bench_r = return_between(bench_close, event_day, day_h) if day_h is not None else None
            row[f"return_{h}d"] = stock_r
            row[f"bench_return_{h}d"] = bench_r
            row[f"excess_return_{h}d"] = (
                stock_r - bench_r
                if (stock_r is not None and bench_r is not None) else None
            )

        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_parquet(out_parquet, index=False)
    out.to_csv(out_csv, index=False)

    # Small human-readable summary (per-ticker outputs dir).
    summary_cols = ["period", "earnings_call_date", "event_price_date"]
    for h in HORIZONS:
        summary_cols += [f"return_{h}d", f"excess_return_{h}d"]
    summary = out[summary_cols].copy()
    for c in summary.columns:
        if c.startswith("return") or c.startswith("excess"):
            summary[c] = summary[c].astype(float).round(4)
    summary_path = tp.outputs_dir / "stock_return_summary.csv"
    tp.outputs_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    print(f"\n================ calculate_post_earnings_returns [{ticker}] summary ================")
    print(f"Benchmark:        {benchmark}")
    print(f"Events priced:    {len(out)}")
    print(f"Horizons:         {HORIZONS}")
    print(f"Outputs:")
    print(f"  {out_parquet}")
    print(f"  {summary_path}")
    print("\nReturns (excess vs benchmark, %):")
    show = summary.copy()
    for h in HORIZONS:
        show[f"er_{h}d"] = (show[f"excess_return_{h}d"] * 100).round(2)
    show_cols = ["period", "event_price_date"] + [f"er_{h}d" for h in HORIZONS]
    print(show[show_cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
