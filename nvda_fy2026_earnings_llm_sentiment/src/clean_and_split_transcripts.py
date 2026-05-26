"""
clean_and_split_transcripts.py
==============================

Per-ticker version of the cleaner/splitter.

Reads:
    data/per_ticker/{TICKER}/transcripts_raw.parquet

Writes:
    data/per_ticker/{TICKER}/transcripts_clean.parquet (+ .csv)
    data/per_ticker/{TICKER}/speaker_turns.parquet     (+ .csv)

Row id pattern:
    row_id = f"{TICKER}-{period}-{section}-{slug(speaker)}-{idx:04d}"

Speaker aliases come from data/config/speaker_aliases.json (the merged
global + per-ticker map).
"""

from __future__ import annotations

import argparse
import re
import sys
import logging
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs  # noqa: E402
from _config import load_speaker_aliases  # noqa: E402


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("clean_split")


# -----------------------------------------------------------------------------
# Text cleaning
# -----------------------------------------------------------------------------

def normalize_whitespace(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# -----------------------------------------------------------------------------
# Section split
# -----------------------------------------------------------------------------

# Strong markers — explicit Q&A section headers. Try these first.
SECTION_MARKERS_QA_STRONG = [
    r"(?m)^\s*question[- ]and[- ]answer (?:session|section)\s*$",
    r"(?m)^\s*questions? (?:and|&) answers?\s*$",
    r"(?m)^\s*q\s*&\s*a\s*$",
]

# Phrase markers — sentences that almost always appear at the prepared/qa
# boundary. Used when no explicit header exists (typical for Motley Fool
# transcripts where the IR head plays operator).
SECTION_MARKERS_QA_PHRASES = [
    r"(?:to ask a question[, ].{0,80}press)",
    r"(?:we (?:will|'ll) (?:now )?(?:go ahead and )?take (?:our|the) first question)",
    r"(?:your (?:first|next) question (?:comes|is) from)",
    r"(?:we (?:will|'ll) (?:now )?(?:open|begin) the (?:call to|question[- ]and[- ]answer))",
    r"(?:may we have (?:the|our) first question)",
    r"(?:please open the line for questions)",
    r"(?:we (?:will|'ll) take a few questions)",
    r"(?:now (?:we'?ll|let's) (?:head|go|move) (?:over )?to investor questions)",
]


def split_prepared_and_qa(clean_text: str) -> tuple[str, str]:
    lower = clean_text.lower()
    qa_pos = -1

    # 1. Strong header markers
    for pat in SECTION_MARKERS_QA_STRONG:
        m = re.search(pat, lower)
        if m:
            qa_pos = m.start()
            break

    # 2. Phrase markers (Motley Fool style)
    if qa_pos == -1:
        candidates = []
        for pat in SECTION_MARKERS_QA_PHRASES:
            for m in re.finditer(pat, lower):
                # Skip phrase mentions in the opening operator boilerplate
                # (e.g. "during the prepared remarks portion of the call, you
                # will be in listen-only mode... to ask a question you will
                # press") which often appear in the first 10% of the call.
                if m.start() > len(lower) * 0.10:
                    candidates.append(m.start())
        if candidates:
            qa_pos = min(candidates)

    # 3. Operator: line past 25% of text
    if qa_pos == -1:
        ops = list(re.finditer(r"\boperator\b", lower))
        for m in ops:
            if m.start() > len(lower) * 0.25:
                qa_pos = m.start()
                break

    # 4. Last-resort heuristic
    if qa_pos == -1:
        cut = int(len(clean_text) * 0.6)
        return clean_text[:cut].strip(), clean_text[cut:].strip()
    return clean_text[:qa_pos].strip(), clean_text[qa_pos:].strip()


# -----------------------------------------------------------------------------
# Speaker-turn extraction
# -----------------------------------------------------------------------------

SPEAKER_LINE_RE = re.compile(
    r"^\s*([A-Z][A-Za-z\.\-']+(?:\s+[A-Z][A-Za-z\.\-']+){0,4})"
    r"(?:\s+--\s+[A-Za-z0-9 ,&/\-\.()]+)?\s*$"
)
SPEAKER_COLON_RE = re.compile(
    r"^\s*([A-Z][A-Za-z\.\-']+(?:\s+[A-Z][A-Za-z\.\-']+){0,4}):\s*(.*)$"
)

# Lenient fallback: same as SPEAKER_COLON_RE but allows up to 6 tokens, any
# capitalization on the first character, and embedded periods. Used only when
# the primary pass found too few speakers.
SPEAKER_COLON_LENIENT_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9\.\-']+(?:\s+[A-Za-z][A-Za-z0-9\.\-']+){0,5}):\s*(.*)$"
)

# Header comment lines that the ingester sometimes injects.
COMMENT_LINE_RE = re.compile(r"^\s*#")

# Words that are NOT real speaker names even though they parse like one.
# These trip false positives in the Motley Fool format because section/
# block headers ("Operator", "Date", "Risks", etc.) end with a colon in the
# transcript. ("Operator" IS a real speaker — handled separately.)
SPEAKER_BLACKLIST = {
    "date", "risks", "summary", "takeaways", "industry glossary",
    "call participants", "image source", "company guidance",
    "need a quote from a motley fool analyst",
    "prepared remarks", "questions and answers", "q&a",
}


def looks_like_speaker_line(line: str) -> bool:
    if "--" in line and len(line) < 200:
        return bool(SPEAKER_LINE_RE.match(line))
    if line.strip().lower() == "operator":
        return True
    return False


def _is_blacklisted_speaker(name: str) -> bool:
    return name.strip().lower() in SPEAKER_BLACKLIST


def split_into_turns(section_text: str, lenient: bool = False) -> list[dict]:
    """Split a section into speaker turns.

    Set ``lenient=True`` to retry with a more permissive name regex when the
    primary pass produced suspiciously few distinct speakers.
    """
    if not section_text:
        return []
    lines = section_text.split("\n")
    turns: list[dict] = []
    current_speaker: str | None = None
    current_buf: list[str] = []
    colon_re = SPEAKER_COLON_LENIENT_RE if lenient else SPEAKER_COLON_RE
    max_tokens = 6 if lenient else 5

    def flush() -> None:
        if current_speaker and current_buf:
            text = " ".join(x.strip() for x in current_buf if x.strip())
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                turns.append({"speaker": current_speaker, "turn_text": text})

    for raw_line in lines:
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if COMMENT_LINE_RE.match(line):
            continue
        if looks_like_speaker_line(line):
            flush()
            head = line.split("--", 1)[0].strip()
            current_speaker = head or line.strip()
            current_buf = []
            continue
        m = colon_re.match(line)
        if (
            m
            and len(m.group(1).split()) <= max_tokens
            and m.group(1).isupper() is False
            and not _is_blacklisted_speaker(m.group(1))
        ):
            flush()
            current_speaker = m.group(1).strip()
            tail = m.group(2).strip()
            current_buf = [tail] if tail else []
            continue
        current_buf.append(line)
    flush()
    return turns


# Heuristic minimum distinct speakers we'd expect per section.
# Prepared remarks: CEO + CFO + sometimes IR head -> 2-3 speakers.
# Q&A: operator + execs + several analysts -> 5+ speakers.
# These thresholds gate the lenient-regex fallback.
MIN_EXPECTED_SPEAKERS_PER_SECTION = {
    "prepared": 2,
    "qa": 4,
}
MIN_EXPECTED_SPEAKERS_DEFAULT = 3


def split_with_fallback(
    section_text: str,
    period: str,
    section_name: str,
    participants_hint: list[str] | None = None,
) -> tuple[list[dict], dict]:
    """Run the primary splitter; if too few speakers are found, retry with the
    lenient regex. Returns (turns, diagnostics) where diagnostics has:
        primary_n_speakers, lenient_n_speakers (or None),
        used_lenient (bool), missing_from_hint (set or None),
        quarantined (bool, True if we still couldn't reach the min).
    """
    min_expected = MIN_EXPECTED_SPEAKERS_PER_SECTION.get(
        section_name, MIN_EXPECTED_SPEAKERS_DEFAULT,
    )
    primary = split_into_turns(section_text, lenient=False)
    primary_speakers = {t["speaker"] for t in primary}
    diag: dict = {
        "period": period,
        "section": section_name,
        "primary_n_speakers": len(primary_speakers),
        "lenient_n_speakers": None,
        "used_lenient": False,
        "missing_from_hint": None,
        "quarantined": False,
        "min_expected": min_expected,
    }

    if len(primary_speakers) >= min_expected:
        if participants_hint:
            diag["missing_from_hint"] = _names_missing_from(primary_speakers, participants_hint)
        return primary, diag

    log.warning(
        "[%s/%s] Only %d distinct speakers found by primary regex (expected >=%d). "
        "Retrying with lenient regex.",
        period, section_name, len(primary_speakers), min_expected,
    )
    lenient = split_into_turns(section_text, lenient=True)
    lenient_speakers = {t["speaker"] for t in lenient}
    diag["lenient_n_speakers"] = len(lenient_speakers)

    if len(lenient_speakers) >= min_expected:
        log.info(
            "[%s/%s] Lenient regex recovered %d speakers (was %d). Using lenient pass.",
            period, section_name,
            len(lenient_speakers), len(primary_speakers),
        )
        diag["used_lenient"] = True
        if participants_hint:
            diag["missing_from_hint"] = _names_missing_from(lenient_speakers, participants_hint)
        return lenient, diag

    log.warning(
        "[%s/%s] Even lenient regex only found %d distinct speakers. "
        "Quarantining this section — analysis will skip it.",
        period, section_name, len(lenient_speakers),
    )
    diag["quarantined"] = True
    if participants_hint:
        diag["missing_from_hint"] = _names_missing_from(
            primary_speakers | lenient_speakers, participants_hint,
        )
    # Still return whichever pass had more turns, so the caller can decide
    # whether to drop them.
    return (lenient if len(lenient) > len(primary) else primary), diag


def _names_missing_from(found: set[str], hint: list[str]) -> list[str]:
    """Return participant names from the hint that the splitter never matched."""
    def _last_name(s: str) -> str:
        words = [w for w in re.split(r"\s+", s.strip()) if w]
        return words[-1].lower() if words else ""

    found_last = {_last_name(s) for s in found}
    out = []
    for h in hint:
        # Hint lines look like "Chief Executive Officer — Timothy D. Cook"
        # or "Chief Executive Officer -- Timothy D. Cook". Try to pull a name.
        # Split on em-dash or "--".
        parts = re.split(r"—|--", h, maxsplit=1)
        candidate = parts[1].strip() if len(parts) == 2 else parts[0].strip()
        if not candidate:
            continue
        if _last_name(candidate) and _last_name(candidate) not in found_last:
            out.append(candidate)
    return out


# -----------------------------------------------------------------------------
# Stable row_id
# -----------------------------------------------------------------------------

def canonicalize_speaker(name: str, aliases: dict[str, str]) -> str:
    key = name.strip().lower()
    return aliases.get(key, name.strip())


def slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", s.strip()).strip("_").lower()
    return s or "unknown"


def make_row_id(ticker: str, period: str, section: str, speaker: str, idx: int) -> str:
    return f"{ticker.upper()}-{period}-{section}-{slug(speaker)}-{idx:04d}"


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
    aliases = load_speaker_aliases(ticker, data_dir)

    if not tp.transcripts_raw.exists():
        log.error("[%s] Input not found: %s", ticker, tp.transcripts_raw)
        log.error("Run:  python src/ingest_pdfs.py --ticker %s", ticker)
        return 1

    df = pd.read_parquet(tp.transcripts_raw)
    log.info("[%s] Loaded %d transcripts.", ticker, len(df))

    # Cache check
    cache_is_fresh = (
        tp.transcripts_clean.exists()
        and tp.speaker_turns.exists()
        and tp.transcripts_raw.stat().st_mtime <= min(
            tp.transcripts_clean.stat().st_mtime,
            tp.speaker_turns.stat().st_mtime,
        )
    )
    if cache_is_fresh:
        prev_clean = pd.read_parquet(tp.transcripts_clean)
        prev_turns = pd.read_parquet(tp.speaker_turns)
        in_periods = set(df["period"])
        done_periods = set(prev_clean["period"])
        if in_periods.issubset(done_periods):
            log.info("[%s] Cache hit — %d period(s) already cleaned (%d turns).",
                     ticker, len(in_periods), len(prev_turns))
            print(f"\n============ clean_and_split [{ticker}] summary ============")
            print(f"Transcripts cached:   {len(prev_clean)}")
            print(f"Speaker turns cached: {len(prev_turns)}")
            return 0
        missing = in_periods - done_periods
        log.info("[%s] Cache partial — re-processing %d new period(s): %s",
                 ticker, len(missing), sorted(missing))
        df = df[df["period"].isin(missing)].copy()
    elif tp.transcripts_clean.exists():
        log.info("[%s] Input parquet newer than cleaned — reprocessing all.", ticker)

    cleaned_rows = []
    turn_rows = []
    diagnostics: list[dict] = []
    for _, row in df.iterrows():
        period = row["period"]
        raw = row.get("transcript_raw") or ""
        # Extract participants hint from "# Call participants" comment block
        # (written by ingest_transcripts.py) before we strip comments.
        participants_hint = _extract_participants_hint_from_header(raw)
        clean = normalize_whitespace(raw)
        prepared, qa = split_prepared_and_qa(clean)

        cleaned_rows.append({
            "ticker": row.get("ticker", ticker),
            "company": row.get("company", ""),
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_quarter": row["fiscal_quarter"],
            "period": period,
            "earnings_call_date": row.get("earnings_call_date"),
            "earnings_call_time": row.get("earnings_call_time"),
            "timezone": row.get("timezone"),
            "source_url": row.get("source_url"),
            "source_name": row.get("source_name"),
            "transcript_title": row.get("transcript_title"),
            "transcript_raw": raw,
            "transcript_clean": clean,
            "prepared_remarks": prepared,
            "qa_section": qa,
            "n_chars_raw": len(raw),
            "n_chars_clean": len(clean),
            "n_chars_prepared": len(prepared),
            "n_chars_qa": len(qa),
        })

        for section_name, section_text in (("prepared", prepared), ("qa", qa)):
            turns, diag = split_with_fallback(
                section_text, period, section_name, participants_hint,
            )
            diagnostics.append(diag)
            if diag["quarantined"]:
                log.warning(
                    "[%s/%s] section '%s' QUARANTINED — keeping turns but flag at "
                    "review time. Found only %d speakers; missing from participants "
                    "hint: %s",
                    ticker, period, section_name, diag.get("primary_n_speakers", 0),
                    diag.get("missing_from_hint") or "n/a",
                )
            for idx, t in enumerate(turns):
                speaker = canonicalize_speaker(t["speaker"], aliases)
                text = t["turn_text"]
                wc = len(text.split())
                turn_rows.append({
                    "row_id": make_row_id(ticker, period, section_name, speaker, idx),
                    "ticker": row.get("ticker", ticker),
                    "company": row.get("company", ""),
                    "fiscal_year": row.get("fiscal_year"),
                    "fiscal_quarter": row["fiscal_quarter"],
                    "period": period,
                    "section": section_name,
                    "speaker": speaker,
                    "turn_text": text,
                    "turn_word_count": wc,
                    "original_index": idx,
                })

    clean_df = pd.DataFrame(cleaned_rows)
    turns_df = pd.DataFrame(turn_rows)

    if tp.transcripts_clean.exists():
        prev_clean = pd.read_parquet(tp.transcripts_clean)
        prev_turns = pd.read_parquet(tp.speaker_turns)
        keep_periods = set(prev_clean["period"]) - set(clean_df["period"])
        if keep_periods:
            clean_df = pd.concat(
                [prev_clean[prev_clean["period"].isin(keep_periods)], clean_df],
                ignore_index=True,
            )
            turns_df = pd.concat(
                [prev_turns[prev_turns["period"].isin(keep_periods)], turns_df],
                ignore_index=True,
            )

    clean_df.to_parquet(tp.transcripts_clean, index=False)
    clean_df.to_csv(tp.transcripts_clean_csv, index=False)
    turns_df.to_parquet(tp.speaker_turns, index=False)
    turns_df.to_csv(tp.speaker_turns_csv, index=False)

    # Write splitter diagnostics so the user can audit any quarantined sections.
    if diagnostics:
        diag_path = tp.outputs_dir / "splitter_diagnostics.csv"
        tp.outputs_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(diagnostics).to_csv(diag_path, index=False)
        log.info("[%s] splitter diagnostics -> %s", ticker, diag_path.name)

    print(f"\n============ clean_and_split [{ticker}] summary ============")
    print(f"Transcripts loaded:   {len(df)}")
    print(f"Transcripts cleaned:  {len(clean_df)}")
    print(f"Speaker turns:        {len(turns_df)}")
    if not turns_df.empty:
        per_q = turns_df.groupby(["period", "section"]).size().unstack(fill_value=0)
        print("\nTurns per quarter/section:")
        print(per_q.to_string())
    n_q = sum(1 for d in diagnostics if d.get("quarantined"))
    n_l = sum(1 for d in diagnostics if d.get("used_lenient"))
    if n_q or n_l:
        print(f"\nSplitter diagnostics: {n_l} sections used lenient regex, "
              f"{n_q} sections QUARANTINED. See outputs/per_ticker/{ticker}/splitter_diagnostics.csv")
    return 0


# -----------------------------------------------------------------------------
# Header helpers
# -----------------------------------------------------------------------------

_PARTICIPANTS_HEADER_RE = re.compile(
    r"^\s*#\s*Call participants\b.*$", re.IGNORECASE | re.MULTILINE,
)
_PARTICIPANT_LINE_RE = re.compile(r"^\s*#\s+(.+\S.+)\s*$")


def _extract_participants_hint_from_header(raw_text: str) -> list[str]:
    """Pull the # Call participants block written by ingest_transcripts.py."""
    if not raw_text:
        return []
    lines = raw_text.split("\n")
    out: list[str] = []
    capturing = False
    for line in lines[:60]:  # only look in the header area
        if _PARTICIPANTS_HEADER_RE.match(line):
            capturing = True
            continue
        if capturing:
            if not line.strip():
                if out:
                    break
                continue
            if not line.lstrip().startswith("#"):
                break
            m = _PARTICIPANT_LINE_RE.match(line)
            if m:
                out.append(m.group(1).strip())
    return out


if __name__ == "__main__":
    sys.exit(main())
