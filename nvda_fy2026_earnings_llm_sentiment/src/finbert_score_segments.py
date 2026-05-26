"""
finbert_score_segments.py
=========================

Per-ticker FinBERT sentiment scoring.

Reads:
    data/per_ticker/{TICKER}/transcripts_clean.parquet
    data/per_ticker/{TICKER}/speaker_turns.parquet

Writes:
    data/per_ticker/{TICKER}/finbert_transcript_sentiment.parquet (+ .csv)
    data/per_ticker/{TICKER}/finbert_speaker_turn_sentiment.parquet (+ .csv)

Resumable: rows already scored (matched on period or row_id) are skipped.

Neutral-fallback mode
---------------------
If torch / transformers is not importable (small sandbox disk, e.g.) every
row gets a deterministic neutral score (positive=0.0, neutral=1.0,
negative=0.0). The output schema is identical so downstream stages run
unchanged. `finbert_backend = "neutral_fallback"` flags these rows.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs  # noqa: E402


MAX_WORDS_PER_CHUNK = 350
BATCH_SAVE_EVERY = 25
MODEL_NAME = "ProsusAI/finbert"


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("finbert")


# -----------------------------------------------------------------------------
# Neutral fallback (used when torch is missing)
# -----------------------------------------------------------------------------

class NeutralFallbackScorer:
    """Returns neutral=1.0 for everything. Lets the pipeline run end-to-end
    without torch on small disks."""

    backend_label = "neutral_fallback"

    def score_text(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            n_chunks = 0
        else:
            n_chunks = max(1, len(text.split()) // MAX_WORDS_PER_CHUNK + 1)
        return {
            "positive": 0.0, "neutral": 1.0, "negative": 0.0,
            "label": "neutral", "num_chunks": n_chunks,
        }


class FinBERTScorer:
    backend_label = "finbert"

    def __init__(self, model_name: str = MODEL_NAME):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading FinBERT (%s) on %s ...", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def score_chunk(self, text: str) -> dict[str, float]:
        with self.torch.no_grad():
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                    max_length=512, padding=True).to(self.device)
            logits = self.model(**inputs).logits[0]
            probs = self.torch.softmax(logits, dim=-1).cpu().numpy()
        out = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for idx, p in enumerate(probs):
            lbl = self.id2label[idx].lower()
            if lbl in out:
                out[lbl] = float(p)
        return out

    def score_text(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            return {"positive": 0.0, "neutral": 1.0, "negative": 0.0,
                    "label": "neutral", "num_chunks": 0}
        chunks = chunk_text_by_words(text, MAX_WORDS_PER_CHUNK)
        if not chunks:
            return {"positive": 0.0, "neutral": 1.0, "negative": 0.0,
                    "label": "neutral", "num_chunks": 0}
        probs = [self.score_chunk(c) for c in chunks]
        pos = float(np.mean([p["positive"] for p in probs]))
        neu = float(np.mean([p["neutral"] for p in probs]))
        neg = float(np.mean([p["negative"] for p in probs]))
        label = max((("positive", pos), ("neutral", neu), ("negative", neg)),
                    key=lambda x: x[1])[0]
        return {"positive": pos, "neutral": neu, "negative": neg,
                "label": label, "num_chunks": len(chunks)}


def chunk_text_by_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def build_scorer():
    """FinBERT if available, otherwise neutral fallback."""
    try:
        return FinBERTScorer()
    except Exception as exc:
        log.warning("FinBERT unavailable (%s) — using neutral-fallback scorer.", exc)
        return NeutralFallbackScorer()


# -----------------------------------------------------------------------------
# Checkpoint I/O
# -----------------------------------------------------------------------------

def backup_existing(path: Path) -> None:
    if path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_suffix(path.suffix + f".bak_{ts}")
        shutil.copy2(path, backup)
        log.info("Backed up %s -> %s", path.name, backup.name)


def save_transcript_scores(df: pd.DataFrame, out_parquet: Path, out_csv: Path) -> None:
    backup_existing(out_parquet)
    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)


def save_turn_scores(df: pd.DataFrame, out_parquet: Path, out_csv: Path) -> None:
    backup_existing(out_parquet)
    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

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

    if not tp.transcripts_clean.exists() or not tp.speaker_turns.exists():
        log.error("[%s] Missing inputs; run clean_and_split first.", ticker)
        return 1

    meta_path = tp.outputs_dir / "finbert_chunking_meta.txt"
    meta_path.write_text(
        f"FinBERT chunking metadata\n"
        f"  model:           {MODEL_NAME}\n"
        f"  max_words/chunk: {MAX_WORDS_PER_CHUNK}\n"
        f"  generated_at:    {datetime.now().isoformat(timespec='seconds')}\n"
    )

    scorer = build_scorer()
    backend = scorer.backend_label

    # -------- transcripts
    clean = pd.read_parquet(tp.transcripts_clean)
    log.info("[%s] Loaded %d transcripts.", ticker, len(clean))

    if tp.finbert_transcript_sentiment.exists():
        prev = pd.read_parquet(tp.finbert_transcript_sentiment)
        done_periods = set(prev["period"])
    else:
        prev = pd.DataFrame()
        done_periods = set()

    transcript_rows = []
    for _, row in clean.iterrows():
        period = row["period"]
        if period in done_periods:
            log.info("[%s/%s] transcript already scored.", ticker, period)
            continue
        log.info("[%s/%s] scoring transcript", ticker, period)
        try:
            full = scorer.score_text(row.get("transcript_clean", ""))
            prep = scorer.score_text(row.get("prepared_remarks", ""))
            qa = scorer.score_text(row.get("qa_section", ""))
        except Exception as exc:
            log.warning("[%s/%s] scoring failed: %s — neutral fallback",
                        ticker, period, exc)
            full = prep = qa = {"positive": 0.0, "neutral": 1.0, "negative": 0.0,
                                "label": "neutral", "num_chunks": 0}
        transcript_rows.append({
            "ticker": row.get("ticker", ticker),
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_quarter": row["fiscal_quarter"],
            "period": period,
            "finbert_backend": backend,
            "full_finbert_positive": full["positive"],
            "full_finbert_neutral": full["neutral"],
            "full_finbert_negative": full["negative"],
            "full_finbert_label": full["label"],
            "full_finbert_num_chunks": full["num_chunks"],
            "prepared_finbert_positive": prep["positive"],
            "prepared_finbert_neutral": prep["neutral"],
            "prepared_finbert_negative": prep["negative"],
            "prepared_finbert_label": prep["label"],
            "prepared_finbert_num_chunks": prep["num_chunks"],
            "qa_finbert_positive": qa["positive"],
            "qa_finbert_neutral": qa["neutral"],
            "qa_finbert_negative": qa["negative"],
            "qa_finbert_label": qa["label"],
            "qa_finbert_num_chunks": qa["num_chunks"],
            "finbert_sentiment_gap": prep["positive"] - qa["positive"],
            "finbert_risk_gap": qa["negative"] - prep["negative"],
            "finbert_conflict_score": abs(full["positive"] - full["negative"]),
        })
        partial = pd.concat([prev, pd.DataFrame(transcript_rows)], ignore_index=True)
        partial = partial.drop_duplicates(subset=["period"], keep="last")
        save_transcript_scores(
            partial,
            tp.finbert_transcript_sentiment,
            tp.finbert_transcript_sentiment_csv,
        )

    # -------- turns
    turns = pd.read_parquet(tp.speaker_turns)
    log.info("[%s] Loaded %d speaker turns.", ticker, len(turns))

    if tp.finbert_speaker_turn_sentiment.exists():
        prev_turns = pd.read_parquet(tp.finbert_speaker_turn_sentiment)
        done_ids = set(prev_turns["row_id"])
    else:
        prev_turns = pd.DataFrame()
        done_ids = set()

    todo = turns[~turns["row_id"].isin(done_ids)].copy()
    log.info("[%s] Turns to score: %d", ticker, len(todo))

    new_rows: list[dict] = []
    for i, (_, row) in enumerate(todo.iterrows(), start=1):
        err = ""
        try:
            res = scorer.score_text(row.get("turn_text", ""))
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            res = {"positive": 0.0, "neutral": 1.0, "negative": 0.0,
                   "label": "neutral", "num_chunks": 0}
        new_rows.append({
            "row_id": row["row_id"],
            "ticker": row.get("ticker", ticker),
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_quarter": row["fiscal_quarter"],
            "period": row["period"],
            "section": row["section"],
            "speaker": row["speaker"],
            "turn_text": row["turn_text"],
            "turn_word_count": row["turn_word_count"],
            "finbert_backend": backend,
            "finbert_positive": res["positive"],
            "finbert_neutral": res["neutral"],
            "finbert_negative": res["negative"],
            "finbert_label": res["label"],
            "finbert_num_chunks": res["num_chunks"],
            "finbert_error_message": err,
        })
        if i % BATCH_SAVE_EVERY == 0:
            partial = pd.concat([prev_turns, pd.DataFrame(new_rows)], ignore_index=True)
            partial = partial.drop_duplicates(subset=["row_id"], keep="last")
            save_turn_scores(
                partial,
                tp.finbert_speaker_turn_sentiment,
                tp.finbert_speaker_turn_sentiment_csv,
            )

    final_turns = pd.concat([prev_turns, pd.DataFrame(new_rows)], ignore_index=True)
    final_turns = final_turns.drop_duplicates(subset=["row_id"], keep="last")
    save_turn_scores(
        final_turns,
        tp.finbert_speaker_turn_sentiment,
        tp.finbert_speaker_turn_sentiment_csv,
    )

    final_transcripts = (
        pd.read_parquet(tp.finbert_transcript_sentiment)
        if tp.finbert_transcript_sentiment.exists() else pd.DataFrame()
    )

    print(f"\n================ finbert_score_segments [{ticker}] summary ================")
    print(f"Backend:                   {backend}")
    print(f"Transcript-level rows:     {len(final_transcripts)}")
    print(f"Turn-level rows total:     {len(final_turns)}")
    print(f"Turn-level rows new:       {len(new_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
