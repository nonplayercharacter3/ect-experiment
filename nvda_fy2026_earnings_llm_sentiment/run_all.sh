#!/usr/bin/env bash
# run_all.sh — run the multi-ticker earnings-call pipeline end-to-end.
#
# Behavior:
# - Loads OPENAI_API_KEY from your shell env or a local .env file.
# - Discovers tickers from data/raw_transcripts/*/ (any subfolder
#   containing .pdf or .txt sources).
# - For each ticker, runs the full per-ticker pipeline. Each stage is
#   checkpointed, so re-running this script after a crash skips
#   already-completed work.
# - After all per-ticker runs, computes the cross-company panel.
#
# Useful environment variables:
#   PYTHON=python3.12 ./run_all.sh
#   USE_MOCK_LLM=1 ./run_all.sh       # avoid OpenAI calls (fake LLM labels)
#   ONLY_TICKER=AAPL ./run_all.sh     # restrict to a single ticker
#
# Pass --check to only verify OpenAI access and exit.

set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

echo "==> Pre-flight: OpenAI API access"
if [[ "${USE_MOCK_LLM:-0}" == "1" ]]; then
  echo "    (skipped — USE_MOCK_LLM=1)"
else
  "$PY" src/check_openai_access.py || true
fi

if [[ "${1:-}" == "--check" ]]; then
  echo "OK — --check requested, stopping here."
  exit 0
fi

# -------- discover tickers --------
TICKERS=$("$PY" - << 'PYEOF'
from pathlib import Path
import sys
sys.path.insert(0, "src")
from _paths import discover_tickers, DEFAULT_DATA_DIR
ts = discover_tickers(DEFAULT_DATA_DIR)
print(" ".join(ts))
PYEOF
)

if [[ -n "${ONLY_TICKER:-}" ]]; then
  TICKERS="$ONLY_TICKER"
fi

if [[ -z "$TICKERS" ]]; then
  echo "No tickers found under data/raw_transcripts/*/. Drop .pdf or .txt files"
  echo "into per-ticker subfolders and re-run."
  exit 0
fi

echo ""
echo "==> Tickers to process: $TICKERS"
echo ""

for T in $TICKERS; do
  echo ""
  echo "================================================================"
  echo " TICKER: $T"
  echo "================================================================"

  echo "-> 1/8 ingest_transcripts.py [$T]"
  "$PY" src/ingest_transcripts.py --ticker "$T"

  echo "-> 2/8 clean_and_split_transcripts.py [$T]"
  "$PY" src/clean_and_split_transcripts.py --ticker "$T"

  echo "-> 3/8 discover_topics_for_ticker.py [$T]"
  "$PY" src/discover_topics_for_ticker.py --ticker "$T"

  echo "-> 4/8 llm_segment_topics.py [$T]"
  "$PY" src/llm_segment_topics.py --ticker "$T"

  echo "-> 5/8 finbert_score_segments.py [$T]"
  "$PY" src/finbert_score_segments.py --ticker "$T"

  echo "-> 6/8 aggregate_topic_features.py [$T]"
  "$PY" src/aggregate_topic_features.py --ticker "$T"

  echo "-> 7/8 calculate_post_earnings_returns.py [$T]"
  "$PY" src/calculate_post_earnings_returns.py --ticker "$T" || \
    echo "   (returns step failed for $T — continuing; analysis will note missing returns)"

  echo "-> 8/8 analyze_topic_sentiment_vs_stock.py [$T]"
  "$PY" src/analyze_topic_sentiment_vs_stock.py --ticker "$T"
done

echo ""
echo "================================================================"
echo " CROSS-COMPANY PANEL"
echo "================================================================"
"$PY" src/analyze_combined_panel.py

echo ""
echo "================================================================"
echo "Done. Open these to see results:"
for T in $TICKERS; do
  echo "  outputs/per_ticker/$T/case_study_report.txt"
done
echo "  outputs/combined/combined_report.md"
echo "  outputs/combined/topic_horizon_heatmap.png"
echo "================================================================"
