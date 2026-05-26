"""
aggregate_topic_features.py
===========================

Per-ticker aggregation: joins LLM labels and FinBERT speaker-turn scores by
row_id and produces one feature row per earnings call with overall + per-topic
features.

The topic taxonomy is loaded from data/taxonomies/{TICKER}_topics.json
(populated by src/discover_topics_for_ticker.py).

Outputs:
    data/per_ticker/{TICKER}/topic_event_features.parquet (+ .csv)
    outputs/per_ticker/{TICKER}/topic_distribution.csv
    outputs/per_ticker/{TICKER}/average_scores_by_topic.csv
"""

from __future__ import annotations

import argparse
import re
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs  # noqa: E402
from _config import taxonomy_topic_names, require_taxonomy  # noqa: E402


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("aggregate")


HIGH_RISK_THRESHOLD = 0.7
HIGH_UNCERTAINTY_THRESHOLD = 0.7


def safe_topic_slug(topic: str) -> str:
    s = topic.lower()
    s = re.sub(r"[/&]+", " ", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown"


def overall_features(group: pd.DataFrame) -> dict:
    n = len(group)
    sent = group.get("sentiment_score", pd.Series(dtype=float))
    conf = group.get("confidence_score", pd.Series(dtype=float))
    unc = group.get("uncertainty_score", pd.Series(dtype=float))
    defn = group.get("defensiveness_score", pd.Series(dtype=float))
    pres = group.get("analyst_pressure_score", pd.Series(dtype=float))
    risk = group.get("risk_intensity_score", pd.Series(dtype=float))
    guid = group.get("guidance_strength_score", pd.Series(dtype=float))
    lbl = group.get("sentiment_label", pd.Series(dtype=str))
    fpos = group.get("finbert_positive", pd.Series(dtype=float))
    fneg = group.get("finbert_negative", pd.Series(dtype=float))

    def mean(s: pd.Series) -> float:
        return float(s.mean()) if len(s) else float("nan")

    pct_high_risk = float((risk >= HIGH_RISK_THRESHOLD).mean()) if len(risk) else 0.0
    pct_high_unc = float((unc >= HIGH_UNCERTAINTY_THRESHOLD).mean()) if len(unc) else 0.0
    pct_neg_or_mixed = float(lbl.isin(["negative", "mixed"]).mean()) if len(lbl) else 0.0

    return {
        "turn_count_labeled": n,
        "avg_llm_sentiment_score": mean(sent),
        "avg_llm_confidence_score": mean(conf),
        "avg_llm_uncertainty_score": mean(unc),
        "avg_llm_defensiveness_score": mean(defn),
        "avg_llm_analyst_pressure_score": mean(pres),
        "avg_llm_risk_intensity_score": mean(risk),
        "avg_llm_guidance_strength_score": mean(guid),
        "pct_high_risk_turns": pct_high_risk,
        "pct_high_uncertainty_turns": pct_high_unc,
        "pct_negative_or_mixed_turns": pct_neg_or_mixed,
        "avg_finbert_positive": mean(fpos),
        "avg_finbert_negative": mean(fneg),
        "max_finbert_negative": float(fneg.max()) if len(fneg) else float("nan"),
    }


def topic_features(group: pd.DataFrame, topic: str) -> dict:
    slug = safe_topic_slug(topic)
    sub = group[group["primary_topic"] == topic]
    n = len(sub)
    if n == 0:
        return {
            f"{slug}_topic_turn_count": 0,
            f"{slug}_topic_avg_llm_sentiment_score": np.nan,
            f"{slug}_topic_avg_llm_risk_intensity_score": np.nan,
            f"{slug}_topic_avg_llm_uncertainty_score": np.nan,
            f"{slug}_topic_pct_negative_or_mixed": np.nan,
            f"{slug}_topic_avg_finbert_positive": np.nan,
            f"{slug}_topic_avg_finbert_negative": np.nan,
            f"{slug}_topic_max_finbert_negative": np.nan,
        }
    sent = sub.get("sentiment_score")
    risk = sub.get("risk_intensity_score")
    unc = sub.get("uncertainty_score")
    lbl = sub.get("sentiment_label")
    fpos = sub.get("finbert_positive")
    fneg = sub.get("finbert_negative")
    return {
        f"{slug}_topic_turn_count": int(n),
        f"{slug}_topic_avg_llm_sentiment_score": float(sent.mean()) if sent is not None else np.nan,
        f"{slug}_topic_avg_llm_risk_intensity_score": float(risk.mean()) if risk is not None else np.nan,
        f"{slug}_topic_avg_llm_uncertainty_score": float(unc.mean()) if unc is not None else np.nan,
        f"{slug}_topic_pct_negative_or_mixed": float(lbl.isin(["negative", "mixed"]).mean()) if lbl is not None else np.nan,
        f"{slug}_topic_avg_finbert_positive": float(fpos.mean()) if fpos is not None else np.nan,
        f"{slug}_topic_avg_finbert_negative": float(fneg.mean()) if fneg is not None else np.nan,
        f"{slug}_topic_max_finbert_negative": float(fneg.max()) if fneg is not None else np.nan,
    }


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

    # Load (and validate) the per-ticker taxonomy.
    require_taxonomy(ticker, data_dir)  # raises with a helpful message if missing
    taxonomy = taxonomy_topic_names(ticker, data_dir)
    log.info("[%s] loaded taxonomy: %d topics", ticker, len(taxonomy))

    if not tp.llm_labeled_turns.exists():
        log.error("[%s] Missing LLM labels: %s", ticker, tp.llm_labeled_turns)
        log.error("Run:  python src/llm_segment_topics.py --ticker %s", ticker)
        return 1
    if not tp.finbert_speaker_turn_sentiment.exists():
        log.error("[%s] Missing FinBERT turn scores: %s", ticker, tp.finbert_speaker_turn_sentiment)
        log.error("Run:  python src/finbert_score_segments.py --ticker %s", ticker)
        return 1

    llm = pd.read_parquet(tp.llm_labeled_turns)
    fin = pd.read_parquet(tp.finbert_speaker_turn_sentiment)
    log.info("[%s] Loaded %d LLM rows, %d FinBERT turn rows.", ticker, len(llm), len(fin))

    if "llm_parse_success" in llm.columns:
        llm = llm[llm["llm_parse_success"] == True].copy()
    log.info("[%s] After dropping failed LLM rows: %d.", ticker, len(llm))

    fin_subset_cols = [
        c for c in [
            "row_id", "finbert_positive", "finbert_neutral", "finbert_negative",
            "finbert_label", "finbert_num_chunks",
        ] if c in fin.columns
    ]
    merged = llm.merge(fin[fin_subset_cols], on="row_id", how="left")
    log.info("[%s] Merged shape: %d rows.", ticker, len(merged))

    # ---- overall + topic features per event ----
    feature_rows: list[dict] = []
    event_keys = ["ticker", "fiscal_year", "fiscal_quarter", "period"]
    for keys, grp in merged.groupby(event_keys, dropna=False):
        t, fy, fq, period = keys
        row = {
            "ticker": t,
            "fiscal_year": fy,
            "fiscal_quarter": fq,
            "period": period,
        }
        row.update(overall_features(grp))
        for topic in taxonomy:
            row.update(topic_features(grp, topic))
        feature_rows.append(row)

    features_df = pd.DataFrame(feature_rows)
    features_df.to_parquet(tp.topic_event_features, index=False)
    features_df.to_csv(tp.topic_event_features_csv, index=False)

    # ---- diagnostics ----
    topic_dist = (
        merged.groupby(["period", "primary_topic"]).size()
        .unstack(fill_value=0).sort_index()
    )
    topic_dist_path = tp.outputs_dir / "topic_distribution.csv"
    tp.outputs_dir.mkdir(parents=True, exist_ok=True)
    topic_dist.to_csv(topic_dist_path)

    avg_by_topic_cols = [
        "sentiment_score", "risk_intensity_score", "uncertainty_score",
        "confidence_score", "guidance_strength_score",
        "finbert_positive", "finbert_negative",
    ]
    avg_by_topic_cols = [c for c in avg_by_topic_cols if c in merged.columns]
    avg_by_topic = merged.groupby("primary_topic")[avg_by_topic_cols].mean().round(4)
    avg_by_topic_path = tp.outputs_dir / "average_scores_by_topic.csv"
    avg_by_topic.to_csv(avg_by_topic_path)

    print(f"\n================ aggregate_topic_features [{ticker}] summary ================")
    print(f"Events aggregated:       {len(features_df)}")
    print(f"Feature columns:         {features_df.shape[1]}")
    print(f"Topics in taxonomy:      {len(taxonomy)}")
    print(f"Outputs:")
    print(f"  {tp.topic_event_features}")
    print(f"  {topic_dist_path}")
    print(f"  {avg_by_topic_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
