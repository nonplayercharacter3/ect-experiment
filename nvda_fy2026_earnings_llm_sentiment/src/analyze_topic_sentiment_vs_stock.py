"""
analyze_topic_sentiment_vs_stock.py
===================================

Per-ticker analysis: merges LLM topic features + FinBERT transcript sentiment
+ stock returns (all 6 horizons) into one final analysis dataset, then
produces a per-ticker case-study report and charts.

The cross-company analysis lives in src/analyze_combined_panel.py.

Inputs:
    data/per_ticker/{TICKER}/topic_event_features.parquet
    data/per_ticker/{TICKER}/finbert_transcript_sentiment.parquet
    data/per_ticker/{TICKER}/stock_returns.parquet
    data/per_ticker/{TICKER}/llm_labeled_turns.parquet
    data/per_ticker/{TICKER}/finbert_speaker_turn_sentiment.parquet

Outputs:
    data/per_ticker/{TICKER}/final_analysis_dataset.parquet (+ .csv)
    outputs/per_ticker/{TICKER}/event_level_summary.csv
    outputs/per_ticker/{TICKER}/topic_scores_by_quarter.csv
    outputs/per_ticker/{TICKER}/topic_horizon_correlation.csv
    outputs/per_ticker/{TICKER}/case_study_report.txt
    outputs/per_ticker/{TICKER}/*.png (several charts)
"""

from __future__ import annotations

import argparse
import re
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs  # noqa: E402
from _config import taxonomy_topic_names  # noqa: E402


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("analyze")


HORIZONS = [1, 3, 5, 7, 10, 21]


def safe_topic_slug(topic: str) -> str:
    s = topic.lower()
    s = re.sub(r"[/&]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def build_final(events: pd.DataFrame, fin_trans: pd.DataFrame,
                returns: pd.DataFrame) -> pd.DataFrame:
    df = events.copy()
    merge_keys = ["ticker", "fiscal_year", "fiscal_quarter", "period"]
    if not fin_trans.empty:
        df = df.merge(fin_trans, on=merge_keys, how="left", suffixes=("", "_fin"))
    if not returns.empty:
        df = df.merge(returns, on=merge_keys, how="left", suffixes=("", "_ret"))
    return df


def write_event_summary(df: pd.DataFrame, out_path: Path) -> None:
    cols = ["period", "earnings_call_date", "turn_count_labeled",
            "avg_llm_sentiment_score", "avg_llm_risk_intensity_score",
            "avg_llm_uncertainty_score", "pct_negative_or_mixed_turns"]
    for h in HORIZONS:
        cols += [f"return_{h}d", f"excess_return_{h}d"]
    keep = [c for c in cols if c in df.columns]
    df[keep].sort_values("period").to_csv(out_path, index=False)


def write_topic_scores_by_quarter(llm: pd.DataFrame, fin_turns: pd.DataFrame,
                                  out_path: Path) -> None:
    if llm.empty:
        return
    # join finbert turn scores into llm rows
    fin_subset = [c for c in ["row_id", "finbert_positive", "finbert_negative"]
                  if c in fin_turns.columns]
    merged = llm.merge(fin_turns[fin_subset], on="row_id", how="left") if fin_subset else llm
    if "llm_parse_success" in merged.columns:
        merged = merged[merged["llm_parse_success"] == True]
    grp = merged.groupby(["period", "primary_topic"])
    agg_cols = {
        "sentiment_score": "mean",
        "risk_intensity_score": "mean",
        "uncertainty_score": "mean",
        "finbert_positive": "mean",
        "finbert_negative": "mean",
    }
    agg_cols = {k: v for k, v in agg_cols.items() if k in merged.columns}
    out = grp.agg(agg_cols).round(4).reset_index()
    out.to_csv(out_path, index=False)


def topic_horizon_correlations(df: pd.DataFrame, taxonomy: list[str]) -> pd.DataFrame:
    """For each topic, Pearson correlation between
    {topic}_topic_avg_llm_sentiment_score and excess_return_{h}d, for each horizon.
    Also computes risk_intensity vs return correlations."""
    rows = []
    for topic in taxonomy:
        slug = safe_topic_slug(topic)
        sent_col = f"{slug}_topic_avg_llm_sentiment_score"
        risk_col = f"{slug}_topic_avg_llm_risk_intensity_score"
        cnt_col = f"{slug}_topic_turn_count"
        if sent_col not in df.columns:
            continue
        for h in HORIZONS:
            er_col = f"excess_return_{h}d"
            if er_col not in df.columns:
                continue
            sub = df[[sent_col, risk_col, cnt_col, er_col]].dropna(
                subset=[sent_col, er_col], how="any")
            n = len(sub)
            if n < 2:
                continue
            sent_rho = (
                float(sub[sent_col].corr(sub[er_col]))
                if sub[sent_col].std() > 0 else np.nan
            )
            risk_rho = (
                float(sub[risk_col].corr(sub[er_col]))
                if risk_col in sub and sub[risk_col].std() > 0 else np.nan
            )
            rows.append({
                "topic": topic,
                "horizon_days": h,
                "n_events": n,
                "rho_sentiment_vs_excess_return": sent_rho,
                "rho_risk_intensity_vs_excess_return": risk_rho,
            })
    return pd.DataFrame(rows)


def write_charts(df: pd.DataFrame, ticker: str, out_dir: Path) -> None:
    # 1. Excess returns by period (all 6 horizons)
    er_cols = [f"excess_return_{h}d" for h in HORIZONS if f"excess_return_{h}d" in df.columns]
    if er_cols and "period" in df.columns:
        sub = df.sort_values("period")
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(len(sub))
        width = 0.13
        for i, col in enumerate(er_cols):
            ax.bar([xi + i * width for xi in x],
                   (sub[col].fillna(0) * 100).values,
                   width=width, label=col.replace("excess_return_", ""))
        ax.set_xticks([xi + width * (len(er_cols) - 1) / 2 for xi in x])
        ax.set_xticklabels(sub["period"], rotation=30)
        ax.set_ylabel("Excess return (%)")
        ax.set_title(f"{ticker} excess returns vs benchmark, all horizons")
        ax.axhline(0, color="black", lw=0.5)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "excess_returns_by_horizon.png", dpi=120)
        plt.close(fig)


def write_correlation_heatmap(corr_df: pd.DataFrame, out_path: Path,
                              title: str) -> None:
    if corr_df.empty:
        return
    pivot = corr_df.pivot_table(
        index="topic", columns="horizon_days",
        values="rho_sentiment_vs_excess_return", aggfunc="first")
    if pivot.empty:
        return
    pivot = pivot.reindex(columns=HORIZONS)
    fig, ax = plt.subplots(figsize=(8, max(3, len(pivot) * 0.4)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c}d" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                        color="black", fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Pearson ρ")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def build_report(ticker: str, df: pd.DataFrame, corr_df: pd.DataFrame) -> str:
    n_events = len(df)
    lines = [
        f"{ticker} Earnings Call Topic / Sentiment Case Study",
        "=" * 72,
        "",
        f"This is a per-ticker case study with n={n_events} events.",
        "Statistical correlations from a single ticker are indicative only;",
        "real significance requires the cross-company panel in",
        "outputs/combined/. The cross-company analysis aggregates events",
        "across many tickers to give meaningful sample sizes.",
        "",
        "1) Event-level summary",
        "-" * 72,
    ]
    want = ["period", "earnings_call_date", "avg_llm_sentiment_score"]
    want += [f"excess_return_{h}d" for h in HORIZONS if f"excess_return_{h}d" in df.columns]
    cols = [c for c in want if c in df.columns]
    show = df.sort_values("period")[cols].copy()
    for c in show.columns:
        if c.startswith("excess_return"):
            show[c] = (show[c].astype(float) * 100).round(2)
        if c == "avg_llm_sentiment_score":
            show[c] = show[c].astype(float).round(3)
    lines.append(show.to_string(index=False))
    if "excess_return_1d" not in df.columns or df.get("excess_return_1d", pd.Series()).isna().all():
        lines.append("")
        lines.append("Note: stock returns are missing — re-run "
                     "calculate_post_earnings_returns.py with network access "
                     "(yfinance/Stooq are unreachable in this environment).")
    lines.append("")
    lines.append("2) Top topic-vs-return correlations (single-ticker, n=" + str(n_events) + ")")
    lines.append("-" * 72)
    if not corr_df.empty:
        # Sort by absolute sentiment correlation, drop NaN
        ranked = corr_df.dropna(subset=["rho_sentiment_vs_excess_return"]).copy()
        ranked["abs_rho"] = ranked["rho_sentiment_vs_excess_return"].abs()
        ranked = ranked.sort_values("abs_rho", ascending=False).head(15)
        for _, r in ranked.iterrows():
            lines.append(
                f"  {r['topic']:<40} {r['horizon_days']:>3}d  "
                f"ρ={r['rho_sentiment_vs_excess_return']:+.3f}  n={r['n_events']}"
            )
    else:
        lines.append("  No correlations available (no per-topic data yet).")
    lines.append("")
    lines.append("Caveats")
    lines.append("-" * 72)
    lines.append("- " + str(n_events) + " events is a case study, not statistical proof.")
    lines.append("- The 21d horizon overlaps with many non-earnings news events;")
    lines.append("  treat it as context, not as a causal earnings-call effect.")
    lines.append("- Sentiment scores come from an LLM and from FinBERT; both can")
    lines.append("  misread sarcasm, hedging, and nuanced tone.")
    lines.append("- The cross-company panel (outputs/combined/) is where to look")
    lines.append("  for correlations with real statistical n.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--outputs-dir", default="outputs")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    ticker = args.ticker.upper()
    tp = ensure_ticker_dirs(ticker, data_dir, outputs_dir)
    taxonomy = taxonomy_topic_names(ticker, data_dir)

    if not tp.topic_event_features.exists():
        log.error("[%s] Missing %s. Run aggregate_topic_features.py first.",
                  ticker, tp.topic_event_features)
        return 1

    events = pd.read_parquet(tp.topic_event_features)
    fin_trans = (
        pd.read_parquet(tp.finbert_transcript_sentiment)
        if tp.finbert_transcript_sentiment.exists() else pd.DataFrame()
    )
    returns = (
        pd.read_parquet(tp.stock_returns)
        if tp.stock_returns.exists() else pd.DataFrame()
    )
    llm = (
        pd.read_parquet(tp.llm_labeled_turns)
        if tp.llm_labeled_turns.exists() else pd.DataFrame()
    )
    fin_turns = (
        pd.read_parquet(tp.finbert_speaker_turn_sentiment)
        if tp.finbert_speaker_turn_sentiment.exists() else pd.DataFrame()
    )

    final = build_final(events, fin_trans, returns)
    final.to_parquet(tp.final_analysis_dataset, index=False)
    final.to_csv(tp.final_analysis_dataset_csv, index=False)

    out_dir = tp.outputs_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    write_event_summary(final, out_dir / "event_level_summary.csv")
    write_topic_scores_by_quarter(llm, fin_turns, out_dir / "topic_scores_by_quarter.csv")

    corr_df = topic_horizon_correlations(final, taxonomy)
    corr_df.to_csv(out_dir / "topic_horizon_correlation.csv", index=False)

    write_charts(final, ticker, out_dir)
    write_correlation_heatmap(
        corr_df, out_dir / "topic_horizon_sentiment_heatmap.png",
        f"{ticker}: per-topic LLM sentiment vs excess return  (Pearson ρ; cells are ρ, n={len(final)})"
    )

    report = build_report(ticker, final, corr_df)
    (out_dir / "case_study_report.txt").write_text(report)

    print(f"\n================ analyze_topic_sentiment_vs_stock [{ticker}] summary ================")
    print(f"Events:                  {len(final)}")
    print(f"Topics in taxonomy:      {len(taxonomy)}")
    print(f"Horizon correlation rows: {len(corr_df)}")
    print(f"Outputs:                 {out_dir}/")
    print(f"  event_level_summary.csv")
    print(f"  topic_scores_by_quarter.csv")
    print(f"  topic_horizon_correlation.csv")
    print(f"  topic_horizon_sentiment_heatmap.png")
    print(f"  excess_returns_by_horizon.png")
    print(f"  case_study_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
