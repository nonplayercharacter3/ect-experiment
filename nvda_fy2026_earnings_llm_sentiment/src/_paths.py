"""
Central path helpers for the multi-ticker earnings-call pipeline.

Every per-ticker artifact lives under:
    data/per_ticker/{TICKER}/...
    outputs/per_ticker/{TICKER}/...

Combined / cross-company outputs live under:
    outputs/combined/...

Shared config / taxonomy / cache:
    data/config/...
    data/taxonomies/...
    data/cache/...
    data/raw_transcripts/{TICKER}/...   (PDFs and/or .txt sources)

Use `paths_for(ticker)` to get a dataclass with every concrete file path,
or use the module-level `data_dir` / `outputs_dir` getters for shared paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"


# -----------------------------------------------------------------------------
# Shared (non per-ticker) paths
# -----------------------------------------------------------------------------

def config_dir(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or DEFAULT_DATA_DIR) / "config"


def taxonomies_dir(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or DEFAULT_DATA_DIR) / "taxonomies"


def cache_dir(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or DEFAULT_DATA_DIR) / "cache"


def raw_transcripts_root(data_dir: Optional[Path] = None) -> Path:
    """Folder holding per-ticker subfolders with .pdf and/or .txt sources."""
    return (data_dir or DEFAULT_DATA_DIR) / "raw_transcripts"


# Backwards-compatible alias for any caller still referring to raw_pdfs.
def raw_pdfs_root(data_dir: Optional[Path] = None) -> Path:
    return raw_transcripts_root(data_dir)


def per_ticker_root(data_dir: Optional[Path] = None) -> Path:
    return (data_dir or DEFAULT_DATA_DIR) / "per_ticker"


def combined_outputs_dir(outputs_dir: Optional[Path] = None) -> Path:
    return (outputs_dir or DEFAULT_OUTPUTS_DIR) / "combined"


def earnings_dates_csv(data_dir: Optional[Path] = None) -> Path:
    return config_dir(data_dir) / "earnings_dates.csv"


def benchmarks_json(data_dir: Optional[Path] = None) -> Path:
    return config_dir(data_dir) / "benchmarks.json"


def speaker_aliases_json(data_dir: Optional[Path] = None) -> Path:
    return config_dir(data_dir) / "speaker_aliases.json"


def taxonomy_json_for(ticker: str, data_dir: Optional[Path] = None) -> Path:
    return taxonomies_dir(data_dir) / f"{ticker.upper()}_topics.json"


# -----------------------------------------------------------------------------
# Per-ticker paths
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TickerPaths:
    ticker: str

    # Inputs (.pdf and/or .txt sources) + raw-text staging
    raw_transcripts_dir: Path
    raw_texts_dir: Path

    @property
    def raw_pdf_dir(self) -> Path:
        """Backwards-compatible alias for raw_transcripts_dir."""
        return self.raw_transcripts_dir

    # Intermediate parquet files
    transcripts_raw: Path
    transcripts_raw_csv: Path
    transcripts_clean: Path
    transcripts_clean_csv: Path
    speaker_turns: Path
    speaker_turns_csv: Path
    llm_labeled_turns: Path
    llm_labeled_turns_csv: Path
    finbert_transcript_sentiment: Path
    finbert_transcript_sentiment_csv: Path
    finbert_speaker_turn_sentiment: Path
    finbert_speaker_turn_sentiment_csv: Path
    topic_event_features: Path
    topic_event_features_csv: Path
    stock_returns: Path
    stock_returns_csv: Path
    final_analysis_dataset: Path
    final_analysis_dataset_csv: Path

    # Per-ticker outputs (charts, reports, summaries)
    outputs_dir: Path

    @property
    def data_dir(self) -> Path:
        return self.transcripts_raw.parent


def paths_for(
    ticker: str,
    data_dir: Optional[Path] = None,
    outputs_dir: Optional[Path] = None,
) -> TickerPaths:
    ticker = ticker.upper()
    base = per_ticker_root(data_dir) / ticker
    out_base = (outputs_dir or DEFAULT_OUTPUTS_DIR) / "per_ticker" / ticker
    sources = raw_transcripts_root(data_dir) / ticker
    raw_texts = base / "raw_texts"

    def p(name: str, ext: str = "parquet") -> Path:
        return base / f"{name}.{ext}"

    return TickerPaths(
        ticker=ticker,
        raw_transcripts_dir=sources,
        raw_texts_dir=raw_texts,
        transcripts_raw=p("transcripts_raw"),
        transcripts_raw_csv=p("transcripts_raw", "csv"),
        transcripts_clean=p("transcripts_clean"),
        transcripts_clean_csv=p("transcripts_clean", "csv"),
        speaker_turns=p("speaker_turns"),
        speaker_turns_csv=p("speaker_turns", "csv"),
        llm_labeled_turns=p("llm_labeled_turns"),
        llm_labeled_turns_csv=p("llm_labeled_turns", "csv"),
        finbert_transcript_sentiment=p("finbert_transcript_sentiment"),
        finbert_transcript_sentiment_csv=p("finbert_transcript_sentiment", "csv"),
        finbert_speaker_turn_sentiment=p("finbert_speaker_turn_sentiment"),
        finbert_speaker_turn_sentiment_csv=p("finbert_speaker_turn_sentiment", "csv"),
        topic_event_features=p("topic_event_features"),
        topic_event_features_csv=p("topic_event_features", "csv"),
        stock_returns=p("stock_returns"),
        stock_returns_csv=p("stock_returns", "csv"),
        final_analysis_dataset=p("final_analysis_dataset"),
        final_analysis_dataset_csv=p("final_analysis_dataset", "csv"),
        outputs_dir=out_base,
    )


def ensure_ticker_dirs(ticker: str,
                       data_dir: Optional[Path] = None,
                       outputs_dir: Optional[Path] = None) -> TickerPaths:
    """Create all per-ticker directories (idempotent) and return the paths."""
    tp = paths_for(ticker, data_dir, outputs_dir)
    tp.raw_transcripts_dir.mkdir(parents=True, exist_ok=True)
    tp.raw_texts_dir.mkdir(parents=True, exist_ok=True)
    tp.transcripts_raw.parent.mkdir(parents=True, exist_ok=True)
    tp.outputs_dir.mkdir(parents=True, exist_ok=True)
    return tp


def discover_tickers(data_dir: Optional[Path] = None) -> list[str]:
    """List ticker subfolders of data/raw_transcripts that contain at least one
    .pdf or .txt source file."""
    root = raw_transcripts_root(data_dir)
    if not root.exists():
        return []
    out = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if any(child.glob("*.pdf")) or any(child.glob("*.txt")):
            out.append(child.name.upper())
    return out
