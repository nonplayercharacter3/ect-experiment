# Multi-Ticker Earnings Call Topic / Sentiment vs Stock Reaction

A research prototype that ingests earnings call transcripts for **any
publicly-traded company**, labels each speaker turn with a per-company
topic taxonomy plus multi-dimensional tone scores (LLM + FinBERT), and
correlates topic-level sentiment with post-earnings excess returns at six
trading-day horizons (1, 3, 5, 7, 10, 21 days).

This is a workflow / research prototype, **not** a production trading
system. The folder name still says `nvda_fy2026_earnings_llm_sentiment/`
for historical reasons, but the pipeline now runs across any number of
tickers in one shot.

---

## What the pipeline does

For each ticker:

1. **Ingest** — reads FactSet `.pdf` transcripts and/or Motley Fool
   exported `.txt` transcripts from `data/raw_transcripts/{TICKER}/`.
   Parses the call date out of the source automatically.
2. **Clean and split** — turns each transcript into one row per speaker
   turn (with a defensive lenient-regex fallback if the primary speaker
   detector misses too many speakers).
3. **Discover topics** — asks the LLM to propose a 10–15 topic taxonomy
   specific to that company (NVDA gets Blackwell / China Export Controls,
   AAPL gets iPhone / Services, etc.). Merges with a universal set
   (Guidance, Margins, Capex, Macro, Regulation, Other) so cross-company
   comparison still works.
4. **LLM segment** — labels every speaker turn with primary topic + six
   tone scores (sentiment, confidence, uncertainty, defensiveness,
   analyst pressure, risk intensity, guidance strength).
5. **FinBERT score** — independent finance-tuned sentiment at the
   transcript level and per speaker turn.
6. **Aggregate** — joins LLM + FinBERT by `row_id` and produces one
   feature row per earnings event (~150 columns of overall + per-topic
   metrics).
7. **Returns** — fetches stock prices via yfinance → Stooq → cached CSV,
   computes excess returns vs the per-ticker benchmark (SOXX for semis,
   QQQ for mega-cap tech, etc.) at 6 horizons.
8. **Analyze per-ticker** — writes a per-ticker case-study report,
   topic-by-quarter table, topic × horizon correlation heatmap.

After all tickers are processed:

9. **Combined panel** — concatenates every event into one panel,
   computes per-topic correlations with `n` labeled, topic × horizon
   heatmap, per-company correlation table, headline report.

---

## Folder structure

```
nvda_fy2026_earnings_llm_sentiment/
├── README.md
├── requirements.txt
├── run_all.sh              # orchestrates the whole pipeline across tickers
├── data/
│   ├── raw_transcripts/    # YOU DROP FILES HERE (per-ticker subfolders)
│   │   ├── NVDA/   *.pdf and/or *.txt
│   │   ├── AAPL/   *.txt
│   │   ├── MSFT/   ...
│   │   └── {TICKER}/
│   ├── config/
│   │   ├── earnings_dates.csv      # auto-populated by ingester
│   │   ├── benchmarks.json         # ticker -> ETF
│   │   └── speaker_aliases.json    # per-ticker name canonicalization
│   ├── taxonomies/
│   │   └── {TICKER}_topics.json    # auto-discovered per ticker
│   ├── per_ticker/                  # all per-ticker intermediates
│   │   └── {TICKER}/
│   │       ├── transcripts_raw.parquet
│   │       ├── transcripts_clean.parquet
│   │       ├── speaker_turns.parquet
│   │       ├── llm_labeled_turns.parquet
│   │       ├── finbert_speaker_turn_sentiment.parquet
│   │       ├── topic_event_features.parquet
│   │       ├── stock_returns.parquet
│   │       └── final_analysis_dataset.parquet
│   └── cache/                       # yfinance / Stooq price cache
├── outputs/
│   ├── per_ticker/{TICKER}/         # per-ticker report + charts
│   └── combined/                    # cross-company panel + correlations
└── src/
    ├── ingest_transcripts.py         # 1. PDFs + Motley Fool txts
    ├── clean_and_split_transcripts.py # 2. clean, section split, speaker turns
    ├── discover_topics_for_ticker.py # 3. LLM-discovered taxonomy per ticker
    ├── llm_segment_topics.py         # 4. per-turn topic + tone labels
    ├── finbert_score_segments.py     # 5. FinBERT cross-validation
    ├── aggregate_topic_features.py   # 6. event-level features
    ├── calculate_post_earnings_returns.py  # 7. 6 horizons + benchmark
    ├── analyze_topic_sentiment_vs_stock.py # 8. per-ticker analysis
    └── analyze_combined_panel.py     # 9. cross-company panel
```

---

## How to add a new ticker

The pipeline supports two transcript formats out of the box:

### Option A: FactSet "Corrected Transcript" PDFs

1. Get the FactSet CallStreet PDFs (you'll need a FactSet subscription
   or download them from the company's IR page if they post them).
2. Drop them at `data/raw_transcripts/{TICKER}/`. Filenames matching
   `{TICKER}-Q?-YYYY.pdf` are auto-detected.
3. The ingester parses the call date out of the FactSet `28-May-2025`
   style header automatically.

### Option B: Motley Fool exported `.txt` transcripts

The pipeline recognizes both the **newer** Motley Fool format (with
`Full Conference Call Transcript` as the transcript-start marker) and
the **older** format (with `Prepared Remarks:` as the marker, plus
multi-line `Name -- Title` speaker headers).

1. Drop `.txt` files at `data/raw_transcripts/{TICKER}/`.
   Filenames matching `{TICKER}_Q?_YYYY.txt` are auto-detected.
2. The ingester parses the call date out of the file body
   (`Thursday, January 29, 2026 at 5 p.m. ET` style).
3. Analyst-written `Takeaways` / `Risks` / `Summary` blocks at the top
   of newer Motley Fool files are stripped automatically — only the
   verbatim transcript flows through to the LLM.

### After dropping files

Run:

```bash
./run_all.sh
```

The orchestrator discovers tickers from the subfolders, runs the full
8-stage per-ticker pipeline for each, then runs the cross-company panel.

To process just one ticker:

```bash
ONLY_TICKER=AAPL ./run_all.sh
```

---

## One-time setup

```bash
cd nvda_fy2026_earnings_llm_sentiment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Set your OpenAI API key as an env variable or in a `.env` file:

```bash
export OPENAI_API_KEY="sk-..."
# or
cp .env.example .env && open .env
```

Verify the key works (1 token, ~$0):

```bash
python src/check_openai_access.py
```

If you don't have / don't want to use a key, run with mock LLM:

```bash
USE_MOCK_LLM=1 ./run_all.sh
```

---

## What gets produced

After a full run, you get:

**Per-ticker:**
- `outputs/per_ticker/{TICKER}/case_study_report.txt` — narrative report
- `outputs/per_ticker/{TICKER}/event_level_summary.csv` — one row per event
- `outputs/per_ticker/{TICKER}/topic_horizon_correlation.csv`
- `outputs/per_ticker/{TICKER}/topic_horizon_sentiment_heatmap.png`
- `outputs/per_ticker/{TICKER}/excess_returns_by_horizon.png`

**Cross-company panel:**
- `outputs/combined/combined_report.md` — the headline read
- `outputs/combined/panel.parquet` — full events panel
- `outputs/combined/topic_horizon_correlations.csv` — per-topic ρ across panel, `n` labeled
- `outputs/combined/event_level_correlations.csv` — whole-call metrics vs returns
- `outputs/combined/per_company_correlations.csv` — per-ticker ρ (indicative)
- `outputs/combined/topic_horizon_heatmap.png` — cross-company visualization
- `outputs/combined/per_company_excess_returns.png`

---

## Return horizons

For each event we compute 6 horizons of post-earnings trading-day
returns (`return_1d`, `_3d`, `_5d`, `_7d`, `_10d`, `_21d`) plus
matching `excess_return_*` columns (stock minus per-ticker benchmark).

Benchmarks come from `data/config/benchmarks.json`:
- Semis (NVDA, AMD, AVGO, INTC, TSM) → **SOXX**
- Mega-cap tech (AAPL, MSFT, GOOGL, META, AMZN) → **QQQ**
- Default if missing → **QQQ**

The 21d horizon is **context, not causation** — too many non-earnings
events can move the stock over a month. Treat the longer horizons as
exploratory.

---

## Resumable / checkpointed stages

Every expensive stage caches its outputs and resumes safely after a
crash, quota error, or Ctrl-C. Re-running `./run_all.sh` will skip
work that's already on disk.

- **clean_and_split** — caches the cleaned parquet; rebuilds only when
  the raw input is newer.
- **discover_topics_for_ticker** — caches `data/taxonomies/{TICKER}_topics.json`.
- **llm_segment_topics** — saves every 10 rows; already-successful rows
  are skipped on rerun. Switching backends triggers a re-label.
- **finbert_score_segments** — saves every 25 rows; row_ids already
  scored are skipped.
- **calculate_post_earnings_returns** — skips if the returns parquet
  already has every period with all 6 horizons.

To force a re-run of a specific stage, delete its output file and
re-run `./run_all.sh`.

---

## Price-data fallback chain

The returns script tries each source in order and uses the first that
returns rows:

1. **yfinance** (Yahoo Finance API).
2. **Stooq** daily CSV at `https://stooq.com/q/d/l/?s={ticker}.us&i=d`
   — no API key required. Successful Stooq fetches are written through
   to `data/cache/{TICKER}.csv` so future runs can stay fully offline.
3. **Cached CSVs** at `data/cache/{TICKER}.csv`. Drop your own files
   there (columns `Date,Close`) if both yfinance and Stooq fail.

If all three fail the script writes an empty returns parquet and the
rest of the pipeline still completes (return columns are NaN).

---

## The one command you usually want

```bash
cd ~/Desktop/ect_experiment/nvda_fy2026_earnings_llm_sentiment && \
  source .venv/bin/activate && \
  ./run_all.sh
```
