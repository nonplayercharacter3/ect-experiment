"""
analyze_combined_panel.py
=========================

Cross-company panel analysis. Walks every per-ticker final_analysis_dataset
parquet under data/per_ticker/*/, concatenates them into one events panel,
and computes correlations across the panel — with `n` labeled so the reader
can see which numbers carry any statistical weight.

Inputs:
    data/per_ticker/{TICKER}/final_analysis_dataset.parquet
    data/per_ticker/{TICKER}/llm_labeled_turns.parquet (for per-topic agg)
    data/taxonomies/{TICKER}_topics.json (per-ticker taxonomies)

Outputs:
    outputs/combined/panel.parquet (+ .csv)
    outputs/combined/event_level_correlations.csv
    outputs/combined/topic_horizon_correlations.csv
    outputs/combined/per_company_correlations.csv
    outputs/combined/topic_horizon_heatmap.png
    outputs/combined/per_company_excess_returns.png
    outputs/combined/combined_report.md
"""

from __future__ import annotations

import argparse
import json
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
from _paths import (  # noqa: E402
    combined_outputs_dir, per_ticker_root, taxonomy_json_for,
)


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("combined")


HORIZONS = [1, 3, 5, 7, 10, 21]

# Topics that show up in fewer than this many events are too sparse to
# correlate. Reported separately as "indicative only".
MIN_N_FOR_TOPIC_CORR = 6


def safe_topic_slug(topic: str) -> str:
    s = topic.lower()
    s = re.sub(r"[/&]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def load_panel(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Returns (events_panel, llm_panel, per_ticker_taxonomies)."""
    pt_root = per_ticker_root(data_dir)
    events_frames: list[pd.DataFrame] = []
    llm_frames: list[pd.DataFrame] = []
    taxonomies: dict[str, list[str]] = {}

    for tdir in sorted(pt_root.iterdir()):
        if not tdir.is_dir():
            continue
        ticker = tdir.name.upper()
        fin_path = tdir / "final_analysis_dataset.parquet"
        if fin_path.exists():
            ev = pd.read_parquet(fin_path)
            if not ev.empty:
                ev["source_ticker"] = ticker
                events_frames.append(ev)
        llm_path = tdir / "llm_labeled_turns.parquet"
        if llm_path.exists():
            llm = pd.read_parquet(llm_path)
            if "llm_parse_success" in llm.columns:
                llm = llm[llm["llm_parse_success"] == True]
            if not llm.empty:
                llm["source_ticker"] = ticker
                llm_frames.append(llm)
        tx_path = taxonomy_json_for(ticker, data_dir)
        if tx_path.exists():
            try:
                blob = json.loads(tx_path.read_text())
                taxonomies[ticker] = [t["name"] for t in blob.get("topics", []) if t.get("name")]
            except Exception as exc:
                log.warning("[%s] couldn't read taxonomy: %s", ticker, exc)

    events_panel = pd.concat(events_frames, ignore_index=True) if events_frames else pd.DataFrame()
    llm_panel = pd.concat(llm_frames, ignore_index=True) if llm_frames else pd.DataFrame()
    return events_panel, llm_panel, taxonomies


def event_level_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    """Whole-call avg sentiment / risk / uncertainty vs excess returns."""
    rows = []
    for metric in [
        "avg_llm_sentiment_score",
        "avg_llm_risk_intensity_score",
        "avg_llm_uncertainty_score",
        "pct_negative_or_mixed_turns",
    ]:
        if metric not in panel.columns:
            continue
        for h in HORIZONS:
            er_col = f"excess_return_{h}d"
            if er_col not in panel.columns:
                continue
            sub = panel[[metric, er_col]].dropna()
            n = len(sub)
            if n < 2 or sub[metric].std() == 0 or sub[er_col].std() == 0:
                rho = np.nan
            else:
                rho = float(sub[metric].corr(sub[er_col]))
            rows.append({
                "metric": metric,
                "horizon_days": h,
                "n_events": n,
                "rho": rho,
            })
    return pd.DataFrame(rows)


def topic_horizon_correlations(panel: pd.DataFrame, llm_panel: pd.DataFrame,
                               taxonomies: dict[str, list[str]]) -> pd.DataFrame:
    """For each topic in any ticker's taxonomy, correlation across the full
    panel between {topic}_topic_avg_llm_sentiment_score and excess returns."""
    all_topics = set()
    for ts in taxonomies.values():
        all_topics.update(ts)

    rows = []
    for topic in sorted(all_topics):
        slug = safe_topic_slug(topic)
        sent_col = f"{slug}_topic_avg_llm_sentiment_score"
        risk_col = f"{slug}_topic_avg_llm_risk_intensity_score"
        if sent_col not in panel.columns:
            continue
        for h in HORIZONS:
            er_col = f"excess_return_{h}d"
            if er_col not in panel.columns:
                continue
            sub = panel[[sent_col, risk_col, er_col]].dropna(
                subset=[sent_col, er_col]) if risk_col in panel.columns \
                else panel[[sent_col, er_col]].dropna()
            n = len(sub)
            if n < 2:
                continue
            sent_rho = (
                float(sub[sent_col].corr(sub[er_col]))
                if sub[sent_col].std() > 0 else np.nan
            )
            risk_rho = (
                float(sub[risk_col].corr(sub[er_col]))
                if risk_col in sub.columns and sub[risk_col].std() > 0 else np.nan
            )
            rows.append({
                "topic": topic,
                "horizon_days": h,
                "n_events": n,
                "rho_sentiment_vs_excess_return": sent_rho,
                "rho_risk_intensity_vs_excess_return": risk_rho,
                "indicative_only": n < MIN_N_FOR_TOPIC_CORR,
            })
    return pd.DataFrame(rows)


def per_company_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker whole-call avg sentiment vs excess return at every horizon."""
    rows = []
    for ticker, sub in panel.groupby("ticker"):
        n = len(sub)
        for h in HORIZONS:
            er_col = f"excess_return_{h}d"
            sent_col = "avg_llm_sentiment_score"
            if sent_col not in sub.columns or er_col not in sub.columns:
                continue
            pair = sub[[sent_col, er_col]].dropna()
            np_ = len(pair)
            if np_ < 2 or pair[sent_col].std() == 0 or pair[er_col].std() == 0:
                rho = np.nan
            else:
                rho = float(pair[sent_col].corr(pair[er_col]))
            rows.append({
                "ticker": ticker,
                "n_events": np_,
                "horizon_days": h,
                "rho_avg_sentiment_vs_excess_return": rho,
                "indicative_only": np_ < MIN_N_FOR_TOPIC_CORR,
            })
    return pd.DataFrame(rows)


def write_topic_heatmap(corr_df: pd.DataFrame, out_path: Path) -> None:
    if corr_df.empty:
        return
    # Pick only topics with reasonable n at at least one horizon.
    keep_topics = (
        corr_df.groupby("topic")["n_events"].max()
        .pipe(lambda s: s[s >= MIN_N_FOR_TOPIC_CORR]).index.tolist()
    )
    sub = corr_df[corr_df["topic"].isin(keep_topics)]
    if sub.empty:
        log.warning("No topics with n >= %d — skipping heatmap.", MIN_N_FOR_TOPIC_CORR)
        return
    pivot = sub.pivot_table(
        index="topic", columns="horizon_days",
        values="rho_sentiment_vs_excess_return", aggfunc="first",
    ).reindex(columns=HORIZONS)
    n_pivot = sub.pivot_table(
        index="topic", columns="horizon_days",
        values="n_events", aggfunc="first",
    ).reindex(columns=HORIZONS)
    fig, ax = plt.subplots(figsize=(9, max(3, len(pivot) * 0.4)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c}d" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            n = n_pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:+.2f}\n(n={int(n)})", ha="center", va="center",
                        color="black", fontsize=6)
    ax.set_title(f"Cross-company topic sentiment vs excess return (Pearson ρ, n labeled)")
    fig.colorbar(im, ax=ax, label="Pearson ρ")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_company_returns_chart(panel: pd.DataFrame, out_path: Path) -> None:
    if "ticker" not in panel.columns:
        return
    available = [f"excess_return_{h}d" for h in HORIZONS if f"excess_return_{h}d" in panel.columns]
    if not available:
        return
    grp = panel.groupby("ticker")[available].mean() * 100
    if grp.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    grp.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean excess return (%)")
    ax.set_title("Average per-event excess return by ticker, all horizons")
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def build_report(panel: pd.DataFrame,
                 event_corr: pd.DataFrame,
                 topic_corr: pd.DataFrame,
                 company_corr: pd.DataFrame) -> str:
    n_events = len(panel)
    n_tickers = panel["ticker"].nunique() if "ticker" in panel.columns else 0
    lines = [
        "# Cross-company Earnings Call Sentiment Panel",
        "",
        f"**Events:** {n_events}  |  **Tickers:** {n_tickers}",
        "",
        "## What's in this panel",
        "",
        "Per-event topic + tone scores from the LLM labeler, joined with",
        "FinBERT scores and post-earnings excess returns at six trading-day",
        "horizons (1, 3, 5, 7, 10, 21d). Excess returns are computed against",
        "the per-ticker benchmark configured in `data/config/benchmarks.json`.",
        "",
        "## Reading guide",
        "",
        "- Correlations with `n` >= 8 start to mean something at this sample size,",
        "  but no single ticker has that many events on its own — these are panel",
        "  correlations across all tickers.",
        f"- Topic correlations with `n < {MIN_N_FOR_TOPIC_CORR}` are flagged as",
        "  `indicative_only` — treat them as hypothesis-generating only.",
        "- The 21d horizon overlaps with many non-earnings news events;",
        "  treat it as context, not as a causal earnings-call effect.",
        "",
        "## 1) Event-level (whole-call) correlations",
        "",
        "Whole-call average tone metrics vs excess returns across the full panel.",
        "",
        "```",
    ]
    if not event_corr.empty:
        ec = event_corr.copy()
        ec["rho"] = ec["rho"].round(3)
        lines.append(ec.to_string(index=False))
    else:
        lines.append("(no event-level correlations available)")
    lines.append("```")
    lines.append("")
    lines.append("## 2) Per-topic correlations across the panel")
    lines.append("")
    lines.append("Topics shown sorted by |ρ| at the 5-day horizon.")
    lines.append("")
    lines.append("```")
    if not topic_corr.empty:
        h5 = topic_corr[topic_corr["horizon_days"] == 5].copy()
        h5 = h5.dropna(subset=["rho_sentiment_vs_excess_return"])
        h5["abs_rho"] = h5["rho_sentiment_vs_excess_return"].abs()
        h5 = h5.sort_values("abs_rho", ascending=False).head(25)
        for _, r in h5.iterrows():
            tag = "  (indicative)" if r["indicative_only"] else ""
            lines.append(
                f"  {r['topic']:<42} ρ={r['rho_sentiment_vs_excess_return']:+.3f}  "
                f"n={int(r['n_events'])}{tag}"
            )
    else:
        lines.append("(no per-topic correlations available)")
    lines.append("```")
    lines.append("")
    lines.append("## 3) Per-company correlations (n is small for each)")
    lines.append("")
    lines.append("```")
    if not company_corr.empty:
        cc = company_corr.copy()
        cc["rho"] = cc["rho_avg_sentiment_vs_excess_return"].round(3)
        wide = cc.pivot_table(index="ticker", columns="horizon_days",
                              values="rho", aggfunc="first")
        wide = wide.reindex(columns=HORIZONS)
        lines.append(wide.to_string())
    else:
        lines.append("(no per-company correlations available)")
    lines.append("```")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- All correlations are Pearson; non-linear effects won't show up.")
    lines.append("- Each event is treated as independent; we are not adjusting for")
    lines.append("  sector or time clustering.")
    lines.append("- The LLM and FinBERT both make systematic mistakes on sarcasm,")
    lines.append("  hedging, and forward-looking language.")
    lines.append("- Excess returns are computed against per-ticker sector ETFs")
    lines.append("  (SOXX for semis, QQQ otherwise) — choice of benchmark moves")
    lines.append("  the numbers.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--outputs-dir", default="outputs")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    out_dir = combined_outputs_dir(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel, llm_panel, taxonomies = load_panel(data_dir)
    if panel.empty:
        log.error("No per-ticker final_analysis_dataset.parquet files found.")
        return 1

    log.info("Loaded panel: %d events across %d tickers",
             len(panel), panel["ticker"].nunique() if "ticker" in panel.columns else 0)

    panel.to_parquet(out_dir / "panel.parquet", index=False)
    panel.to_csv(out_dir / "panel.csv", index=False)

    event_corr = event_level_correlations(panel)
    event_corr.to_csv(out_dir / "event_level_correlations.csv", index=False)

    topic_corr = topic_horizon_correlations(panel, llm_panel, taxonomies)
    topic_corr.to_csv(out_dir / "topic_horizon_correlations.csv", index=False)

    company_corr = per_company_correlations(panel)
    company_corr.to_csv(out_dir / "per_company_correlations.csv", index=False)

    write_topic_heatmap(topic_corr, out_dir / "topic_horizon_heatmap.png")
    write_company_returns_chart(panel, out_dir / "per_company_excess_returns.png")

    report = build_report(panel, event_corr, topic_corr, company_corr)
    (out_dir / "combined_report.md").write_text(report)

    print(f"\n================ analyze_combined_panel summary ================")
    print(f"Events in panel:         {len(panel)}")
    print(f"Tickers:                 {panel['ticker'].nunique() if 'ticker' in panel.columns else 0}")
    print(f"Event-level rows:        {len(event_corr)}")
    print(f"Topic-horizon rows:      {len(topic_corr)}")
    print(f"Per-company rows:        {len(company_corr)}")
    print(f"Outputs:                 {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
