"""
ingest_transcripts.py
=====================

Unified ingester: converts both FactSet "Corrected Transcript" PDFs AND
Motley Fool earnings-call .txt exports into the plain-text format the
rest of the pipeline expects, and populates the per-ticker raw parquet.

Inputs
------
data/raw_transcripts/{TICKER}/*.pdf      (FactSet CallStreet)
data/raw_transcripts/{TICKER}/*.txt      (Motley Fool exports)

Outputs
-------
data/per_ticker/{TICKER}/raw_texts/{period}.txt
data/per_ticker/{TICKER}/transcripts_raw.parquet  (+ .csv)
data/config/earnings_dates.csv                    (appended/validated)

Filename → period:
    Matches `Q?[-_ ](20\\d\\d)` anywhere in the stem.
    NVDA-Q1-2026.pdf  -> Q1_2026
    AAPL_Q1_2026.txt  -> Q1_2026

PDF path (FactSet)
------------------
pdfplumber -> strip dotted dividers, page numbers, disclaimers, etc. ->
detect `Name\\nTitle` pairs and rewrite as `Name -- Title`. Parse the
`28-May-2025`-style header date.

TXT path (Motley Fool)
----------------------
Skip the 4-line ALL-CAPS header (COMPANY/TITLE/URL/SCRAPED) + divider.
Find the DATE block, parse the human-readable date string ("Thursday,
January 29, 2026 at 5 p.m. ET" / "Oct. 29, 2025 at 5:30 p.m. ET" / etc).
Skip the Motley-Fool-written analyst commentary (TAKEAWAYS / RISKS /
SUMMARY / INDUSTRY GLOSSARY) by starting the body at the first
`Operator:` line. Speakers in the body are `Name:` on their own line.

The CALL PARTICIPANTS block is extracted and prepended to the output
text as a comment block so the downstream splitter's defensive
fallback can use it to validate speaker names.

Cache behavior
--------------
Each source file is re-extracted only when its mtime > the .txt mtime.
The raw parquet is rebuilt whenever any per-ticker .txt is newer.
"""
from __future__ import annotations

import argparse
import re
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable

try:
    import pdfplumber  # noqa: F401
except ImportError:
    sys.stderr.write(
        "ingest_transcripts.py needs the `pdfplumber` package for PDF input.\n"
        "Install it with:  pip install pdfplumber\n"
        "(.txt files don't require it.)\n"
    )
    pdfplumber = None  # type: ignore
import pandas as pd

# Local helpers (sibling files).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import ensure_ticker_dirs, paths_for  # noqa: E402
from _config import (  # noqa: E402
    append_earnings_row,
    earnings_row_for,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("ingest_transcripts")


# -----------------------------------------------------------------------------
# Filename → period
# -----------------------------------------------------------------------------

PERIOD_RE = re.compile(r"Q([1-4])[-_ ](20\d{2})", re.IGNORECASE)


def period_from_filename(p: Path) -> str | None:
    m = PERIOD_RE.search(p.stem)
    if not m:
        return None
    return f"Q{m.group(1)}_{m.group(2)}"


# -----------------------------------------------------------------------------
# Shared FactSet/PDF helpers (unchanged from ingest_pdfs.py)
# -----------------------------------------------------------------------------

NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"1-877-FACTSET", re.IGNORECASE),
    re.compile(r"www\.callstreet\.com", re.IGNORECASE),
    re.compile(r"Copyright\s*©", re.IGNORECASE),
    re.compile(r"Total Pages:\s*\d+", re.IGNORECASE),
    re.compile(r"Corrected Transcript", re.IGNORECASE),
    re.compile(r"^\s*Q\s*[12345]\s+20\d{2}\s+Earnings Call\s*$", re.IGNORECASE),
    re.compile(r"^\s*[A-Z][A-Za-z &\.\-]+Corp\.\s*\([A-Z\.]+\)\s*$"),
    re.compile(r"^\s*[A-Z][A-Za-z &\.\-]+Inc\.\s*\([A-Z\.]+\)\s*$"),
    re.compile(r"^\s*\d{1,2}-[A-Za-z]{3}-20\d{2}\s*$"),
    # Motley Fool footer block at end of older-format files.
    re.compile(r"^\s*Duration\s*:\s*\d+\s*minutes?\s*$", re.IGNORECASE),
    re.compile(r"^\s*Call participants\s*:\s*$", re.IGNORECASE),
    re.compile(r"^\s*\[Operator signoff\]\s*$", re.IGNORECASE),
    re.compile(r"More\s+[A-Z]{2,6}\s+analysis", re.IGNORECASE),
    re.compile(r"^\s*This article is a transcript", re.IGNORECASE),
]
DOTTED_DIVIDER_RE = re.compile(r"^\s*\.{20,}\s*$")
END_OF_TRANSCRIPT_MARKERS = [
    re.compile(r"^\s*Disclaimer\s*$"),
    re.compile(r"The information herein is based on sources we believe", re.IGNORECASE),
    re.compile(r"^\s*THE INFORMATION PROVIDED TO YOU HEREUNDER", re.IGNORECASE),
]

FACTSET_DATE_RE = re.compile(r"\b(\d{1,2})-([A-Za-z]{3})-(20\d{2})\b")
MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12, "sept": 9,
}

# A title line either STARTS with a role word (FactSet style "Chief Executive
# Officer & ...") OR contains a role word after a "--" delimiter
# (Motley Fool older style "Goldman Sachs -- Analyst").
_TITLE_WORDS = (
    r"Analyst|Co-Founder|Chief|President|Vice President|Vice-President|"
    r"Executive Vice|Senior|Managing|Director|Head|Founder|Chairman|"
    r"Officer|Investor Relations"
)
TITLE_LINE_RE = re.compile(
    rf"^\s*(?:{_TITLE_WORDS})\b",
    re.IGNORECASE,
)
TITLE_AFTER_DASH_RE = re.compile(
    rf"--\s+(?:{_TITLE_WORDS})\b",
    re.IGNORECASE,
)
NAME_LINE_RE = re.compile(
    r"^\s*([A-Z][A-Za-z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][A-Za-z'\-]+){1,3})"
    r"(?:\s+[QA])?\s*$"
)
TRAILING_QA_RE = re.compile(r"\s+[QA]\s*$")
SECTION_HEADERS = {
    "MANAGEMENT DISCUSSION SECTION",
    "QUESTION AND ANSWER SECTION",
    "CORPORATE PARTICIPANTS",
    "OTHER PARTICIPANTS",
}


def parse_factset_date(raw_text: str) -> str | None:
    head = raw_text[:3000]
    for m in FACTSET_DATE_RE.finditer(head):
        day = int(m.group(1))
        mon = MONTHS.get(m.group(2).lower())
        year = int(m.group(3))
        if mon is None:
            continue
        return f"{year:04d}-{mon:02d}-{day:02d}"
    return None


def strip_factset_noise(lines: Iterable[str]) -> list[str]:
    out: list[str] = []
    for raw in lines:
        if any(p.search(raw) for p in END_OF_TRANSCRIPT_MARKERS):
            break
        if any(p.search(raw) for p in NOISE_LINE_PATTERNS):
            continue
        if DOTTED_DIVIDER_RE.match(raw):
            continue
        out.append(raw)
    return out


def looks_like_factset_name(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if s.upper() in SECTION_HEADERS:
        return False
    return bool(NAME_LINE_RE.match(s))


def looks_like_factset_title(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 200:
        return False
    if TITLE_LINE_RE.search(s):
        return True
    if TITLE_AFTER_DASH_RE.search(s):
        return True
    # FactSet PDF titles often contain a comma ("Co-Founder, President, ...").
    # Only accept comma-only matches if they look like role text (not random
    # body sentences that happen to have commas).
    if "," in s and len(s) < 120 and not s.endswith("."):
        return True
    return False


def clean_factset_title(title: str) -> str:
    s = title.strip()
    s = re.sub(r"\s+[QA]\s*$", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def normalize_factset_to_speaker_format(cleaned_lines: list[str]) -> str:
    out_lines: list[str] = []
    i = 0
    n = len(cleaned_lines)
    in_participants_block = False
    while i < n:
        line = cleaned_lines[i].rstrip()
        stripped = line.strip()
        upper = stripped.upper()
        if upper in SECTION_HEADERS:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append(upper)
            out_lines.append("")
            in_participants_block = upper in {"CORPORATE PARTICIPANTS", "OTHER PARTICIPANTS"}
            i += 1
            continue
        if in_participants_block:
            if stripped.startswith("Operator:") or upper.startswith("OPERATOR:"):
                in_participants_block = False
            else:
                i += 1
                continue
        if stripped.startswith("Operator:"):
            out_lines.append("")
            out_lines.append("Operator -- Operator")
            tail = stripped[len("Operator:"):].strip()
            if tail:
                out_lines.append(tail)
            i += 1
            continue
        if looks_like_factset_name(stripped) and i + 1 < n and looks_like_factset_title(cleaned_lines[i + 1]):
            name = TRAILING_QA_RE.sub("", stripped).strip()
            title = clean_factset_title(cleaned_lines[i + 1])
            out_lines.append("")
            out_lines.append(f"{name} -- {title}")
            i += 2
            continue
        if stripped:
            out_lines.append(stripped)
        i += 1
    collapsed: list[str] = []
    blank_run = 0
    for ln in out_lines:
        if ln == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append(ln)
        else:
            blank_run = 0
            collapsed.append(ln)
    return "\n".join(collapsed).strip() + "\n"


def extract_pdf_text(pdf_path: Path) -> str:
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            pages.append(t)
    return "\n".join(pages)


def process_factset_pdf(pdf_path: Path, ticker: str, period: str) -> tuple[str, str | None]:
    """Returns (normalized_body_text, parsed_date or None)."""
    if pdfplumber is None:
        raise RuntimeError("pdfplumber is required to ingest PDFs; install it via requirements.txt")
    raw = extract_pdf_text(pdf_path)
    parsed_date = parse_factset_date(raw)
    lines = raw.split("\n")
    cleaned = strip_factset_noise(lines)
    normalized = normalize_factset_to_speaker_format(cleaned)
    return normalized, parsed_date


# -----------------------------------------------------------------------------
# Motley Fool .txt parsing
# -----------------------------------------------------------------------------

# The 4-line ALL-CAPS metadata header at the top of every Motley Fool dump.
MOTLEY_HEADER_KEYS = ("COMPANY", "TITLE", "URL", "SCRAPED")
MOTLEY_DIVIDER_RE = re.compile(r"^[─\-_=]{10,}\s*$")

# Section headers used inside the file (case-insensitive).
MOTLEY_SECTION_HEADERS = {
    "date", "call participants", "takeaways", "risks", "summary",
    "industry glossary", "prepared remarks", "questions and answers",
    "questions & answers", "q&a", "operator",
}

# Markers that signal "the verbatim transcript starts on the NEXT line."
# We try these in order, then fall back to the first Operator: line.
TRANSCRIPT_START_PATTERNS = [
    re.compile(r"^\s*Full Conference Call Transcript\s*$", re.IGNORECASE),  # newer fool format
    re.compile(r"^\s*Prepared Remarks\s*:\s*$", re.IGNORECASE),               # older fool format
]
OPERATOR_START_RE = re.compile(r"^\s*operator\s*:", re.IGNORECASE)

# Date strings observed:
#   "Thursday, January 29, 2026 at 5 p.m. ET"
#   "Oct. 29, 2025 at 5:30 p.m. ET"
#   "Wednesday, Feb. 25, 2026 at 5 p.m. ET"
#   "Jan. 30, 2025 at 5 p.m. ET"
# Split into a date piece and a time piece; parse separately for robustness.
MOTLEY_DATE_PATTERNS = [
    # Weekday, Month dd, yyyy
    re.compile(
        r"(?:[A-Za-z]+day,\s+)?"          # optional weekday
        r"([A-Za-z]+\.?)\s+(\d{1,2}),\s+(\d{4})",  # month, day, year
    ),
]
MOTLEY_TIME_PATTERN = re.compile(
    r"(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\s*([A-Z]{2,3}T?)?",
    re.IGNORECASE,
)


def _normalize_month_word(s: str) -> str:
    s = s.strip().rstrip(".").lower()
    return s


def parse_motley_date(line: str) -> tuple[str | None, str | None, str | None]:
    """Parse a Motley Fool date string. Returns (YYYY-MM-DD, HH:MM, tz) or Nones."""
    if not line:
        return (None, None, None)
    iso_date = None
    iso_time = None
    tz_str = None

    for pat in MOTLEY_DATE_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        mon_word = _normalize_month_word(m.group(1))
        mon = MONTHS.get(mon_word) or MONTHS.get(mon_word[:3])
        if mon is None:
            continue
        try:
            day = int(m.group(2))
            year = int(m.group(3))
            iso_date = f"{year:04d}-{mon:02d}-{day:02d}"
            break
        except (ValueError, IndexError):
            continue

    tm = MOTLEY_TIME_PATTERN.search(line)
    if tm:
        try:
            hh = int(tm.group(1))
            mm = int(tm.group(2)) if tm.group(2) else 0
            ampm = (tm.group(3) or "").lower().replace(".", "")
            if ampm == "pm" and hh < 12:
                hh += 12
            if ampm == "am" and hh == 12:
                hh = 0
            iso_time = f"{hh:02d}:{mm:02d}"
            if tm.group(4):
                tz_str = tm.group(4).upper()
        except (ValueError, IndexError):
            pass

    return (iso_date, iso_time, tz_str)


# Crude ET -> IANA mapping (we never need this with super high fidelity —
# the returns calculator just uses it to decide before/during/after market).
TZ_ABBREV_TO_IANA = {
    "ET": "America/New_York",
    "EDT": "America/New_York",
    "EST": "America/New_York",
    "PT": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "PST": "America/Los_Angeles",
    "CT": "America/Chicago",
    "MT": "America/Denver",
}


def extract_motley_call_participants(lines: list[str], start_idx: int) -> list[str]:
    """Return the list of participant lines following a 'Call participants' header.

    Older Motley Fool files have a Contents/TOC where "Call Participants" appears
    as a navigation entry rather than the actual participants block. We detect
    that case by requiring at least one of the next few non-empty lines to
    contain a name/title delimiter ('--' or em-dash). Otherwise we return [].
    """
    out: list[str] = []
    # Peek ahead up to 25 lines: stop at any section header or the
    # transcript-start marker, and reject TOC-style blocks.
    j = start_idx + 1
    while j < len(lines):
        s = lines[j].strip()
        # Stop conditions
        if s.lower() in MOTLEY_SECTION_HEADERS:
            break
        if any(p.match(s) for p in TRANSCRIPT_START_PATTERNS):
            break
        if s.lower() in {"contents", "contents:"}:
            break
        if s:
            out.append(s)
        j += 1
        if len(out) > 30:
            break
    # Defensive: a real participants block has name+title delimiters.
    has_delim = any(("--" in s) or ("—" in s) for s in out)
    if not has_delim:
        return []
    return out


def process_motley_txt(
    txt_path: Path,
    ticker: str,
    period: str,
) -> tuple[str, str | None, str | None, str | None, list[str]]:
    """Returns (cleaned_body, iso_date, iso_time, iana_tz, participants)."""
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.split("\n")

    # 1. Skip the 4-line ALL-CAPS metadata header + divider, if present.
    start = 0
    for i, line in enumerate(lines[:15]):
        stripped = line.strip()
        # Header lines look like "COMPANY  : ..."
        if any(stripped.startswith(k + " ") or stripped.startswith(k + ":") for k in MOTLEY_HEADER_KEYS):
            continue
        if MOTLEY_DIVIDER_RE.match(stripped):
            start = i + 1
            break
        if not stripped:
            continue
    # If no divider was found, start = 0 (treat whole file as body).

    body_lines = lines[start:]

    # 2. Scan for DATE block, CALL PARTICIPANTS block, and the
    # transcript-start marker. We need a FULL pass for date/participants since
    # they live in the preamble; the start marker we record as we go.
    iso_date = None
    iso_time = None
    tz_iana = None
    participants: list[str] = []
    start_idx: int | None = None
    start_via: str | None = None

    # Also look for a date encoded inline as "Jan 30, 2025" — older format
    # puts the date on its own line right after "Q1 2025 Earnings Call" or
    # similar, without a "Date" header.
    inline_date_candidates: list[int] = []

    for i, line in enumerate(body_lines):
        stripped = line.strip()
        lower = stripped.lower()
        if lower == "date":
            for k in range(i + 1, min(i + 5, len(body_lines))):
                cand = body_lines[k].strip()
                if not cand:
                    continue
                d, t, tz = parse_motley_date(cand)
                if d:
                    iso_date = d
                if t:
                    iso_time = t
                if tz:
                    tz_iana = TZ_ABBREV_TO_IANA.get(tz, tz_iana)
                break
            continue
        if lower == "call participants":
            participants = extract_motley_call_participants(body_lines, i)
            continue
        # Newer/older transcript start markers.
        if start_idx is None:
            for pat in TRANSCRIPT_START_PATTERNS:
                if pat.match(stripped):
                    start_idx = i + 1
                    start_via = stripped
                    break
        # Capture inline date candidates from the preamble for the older format
        # (lines like "Jan 30, 2025" sitting on their own).
        if start_idx is None and iso_date is None and len(stripped) < 60:
            d, t, tz = parse_motley_date(stripped)
            if d:
                iso_date = iso_date or d
                if t and not iso_time:
                    iso_time = t
                if tz and not tz_iana:
                    tz_iana = TZ_ABBREV_TO_IANA.get(tz, tz_iana)

    # Last-resort: first Operator: line (loses prepared remarks but better
    # than skipping nothing if both markers are absent).
    if start_idx is None:
        for i, line in enumerate(body_lines):
            if OPERATOR_START_RE.match(line.strip()):
                start_idx = i
                start_via = "operator-fallback"
                log.warning(
                    "[%s/%s] No 'Full Conference Call Transcript' or "
                    "'Prepared Remarks:' marker found in %s — falling back to "
                    "first Operator: line. Prepared remarks may be missing.",
                    ticker, period, txt_path.name,
                )
                break

    if start_idx is None:
        log.warning(
            "[%s/%s] No transcript-start marker AND no Operator: line in %s — "
            "using full post-header body. Analyst commentary may leak in.",
            ticker, period, txt_path.name,
        )
        verbatim_lines = body_lines
    else:
        log.info("[%s/%s] transcript-start marker: %s (line %d of body)",
                 ticker, period, start_via, start_idx)
        verbatim_lines = body_lines[start_idx:]

    # 3. Older format (start_via == "Prepared Remarks:") uses the FactSet-like
    # multi-line pattern "Name\n--\nTitle\nbody". Strip the literal "--" lines
    # and run the FactSet name+title pair detector so the downstream splitter
    # sees a single "Name -- Title" header.
    is_older_format = bool(
        start_via and start_via.lower().startswith("prepared remarks")
    )
    if is_older_format:
        # Drop standalone "--" divider lines and the Motley Fool footer block.
        kept = []
        for ln in verbatim_lines:
            if re.match(r"^\s*--\s*$", ln):
                continue
            # Older format also has a "Questions & Answers:" header — keep
            # but not as text; emit blank.
            if re.match(r"^\s*Questions?\s*&\s*Answers?\s*:?\s*$", ln, re.IGNORECASE):
                kept.append("")
                continue
            kept.append(ln.rstrip())
        # Strip the noise patterns (Duration: 0 minutes, Call participants:,
        # etc.) that live in the footer block.
        kept = strip_factset_noise(kept)
        # Apply FactSet name-title pair normalization. (Reuse the helper but
        # feed it the already-cleaned lines.)
        body = normalize_factset_to_speaker_format(kept)
    else:
        # Newer format: light cleanup only — collapse blank-line runs.
        cleaned = [l.rstrip() for l in verbatim_lines]
        collapsed: list[str] = []
        blank_run = 0
        for ln in cleaned:
            if not ln.strip():
                blank_run += 1
                if blank_run <= 1:
                    collapsed.append("")
            else:
                blank_run = 0
                collapsed.append(ln)
        body = "\n".join(collapsed).strip() + "\n"

    return body, iso_date, iso_time, tz_iana, participants


# -----------------------------------------------------------------------------
# Output file header
# -----------------------------------------------------------------------------

def header_block(
    ticker: str,
    period: str,
    src_name: str,
    src_kind: str,
    participants: list[str] | None = None,
) -> str:
    """Comment-prefixed header — downstream parsers ignore `#`-prefixed lines."""
    fy = period.split("_")[1]
    q = period.split("_")[0]
    lines = [
        f"# {ticker} {q} FY{fy} Earnings Call Transcript ({src_kind}: {src_name})",
        "",
    ]
    if participants:
        lines.append("# Call participants (for reference, ignored by splitter):")
        for p in participants:
            lines.append(f"#   {p}")
        lines.append("")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Drivers
# -----------------------------------------------------------------------------

def needs_rebuild(src: Path, dst: Path) -> bool:
    if not dst.exists():
        return True
    return src.stat().st_mtime > dst.stat().st_mtime


def process_source_file(
    src_path: Path,
    ticker: str,
    txt_out_dir: Path,
    data_dir: Path,
) -> tuple[Path, int, str, str | None] | None:
    """Returns (out_path, byte_size, period, parsed_date)."""
    period = period_from_filename(src_path)
    if not period:
        log.warning("[%s] Skipping %s — could not infer period from filename.",
                    ticker, src_path.name)
        return None

    out_path = txt_out_dir / f"{period}.txt"
    parsed_date = None
    parsed_time: str | None = None
    parsed_tz: str | None = None
    participants: list[str] = []
    src_kind = src_path.suffix.lower().lstrip(".")

    if not needs_rebuild(src_path, out_path):
        log.info("[%s/%s] cached (%s newer than source)", ticker, period, out_path.name)
        _maybe_update_earnings_csv(ticker, period, None, None, None, data_dir)
        return (out_path, out_path.stat().st_size, period, None)

    log.info("[%s/%s] extracting %s ...", ticker, period, src_path.name)
    if src_kind == "pdf":
        body, parsed_date = process_factset_pdf(src_path, ticker, period)
    elif src_kind == "txt":
        body, parsed_date, parsed_time, parsed_tz, participants = process_motley_txt(
            src_path, ticker, period,
        )
    else:
        log.warning("[%s/%s] unknown source extension .%s — skipping.",
                    ticker, period, src_kind)
        return None

    head = header_block(ticker, period, src_path.name, src_kind.upper(), participants)
    out_path.write_text(head + body, encoding="utf-8")
    log.info(
        "[%s/%s] wrote %s (%d chars; date=%s, time=%s)",
        ticker, period, out_path.name, out_path.stat().st_size,
        parsed_date or "?", parsed_time or "?",
    )
    _maybe_update_earnings_csv(ticker, period, parsed_date, parsed_time, parsed_tz, data_dir)
    return (out_path, out_path.stat().st_size, period, parsed_date)


def _maybe_update_earnings_csv(
    ticker: str,
    period: str,
    parsed_date: str | None,
    parsed_time: str | None,
    parsed_tz: str | None,
    data_dir: Path,
) -> None:
    """Add the (ticker, period) row to earnings_dates.csv if missing.

    Validate (warn on mismatch) if already present.
    """
    existing = earnings_row_for(ticker, period, data_dir)
    if existing is None:
        if not parsed_date:
            log.info(
                "[%s/%s] No earnings_dates.csv row and no date parsed — "
                "skipping CSV update. Add manually if needed.",
                ticker, period,
            )
            return
        fq = period.split("_")[0]
        fy = period.split("_")[1]
        row = {
            "ticker": ticker,
            "period": period,
            "fiscal_year": fy,
            "fiscal_quarter": fq,
            "earnings_call_date": parsed_date,
            "earnings_call_time": parsed_time or "17:00",
            "timezone": parsed_tz or "America/New_York",
        }
        append_earnings_row(row, data_dir)
        log.info("[%s/%s] Added new row to earnings_dates.csv (date=%s)",
                 ticker, period, parsed_date)
        return
    if parsed_date and existing.get("earnings_call_date") and existing["earnings_call_date"] != parsed_date:
        log.warning(
            "[%s/%s] earnings_dates.csv says %s but source looks like %s "
            "— keeping CSV value.", ticker, period,
            existing.get("earnings_call_date"), parsed_date,
        )


_COMPANY_NAMES = {
    "NVDA": "NVIDIA Corporation",
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc.",
    "META": "Meta Platforms, Inc.",
    "AMZN": "Amazon.com, Inc.",
    "TSLA": "Tesla, Inc.",
    "AMD": "Advanced Micro Devices, Inc.",
    "AVGO": "Broadcom Inc.",
    "INTC": "Intel Corporation",
    "TSM": "Taiwan Semiconductor Manufacturing Company",
}


def _company_for(ticker: str) -> str:
    return _COMPANY_NAMES.get(ticker.upper(), ticker.upper())


def materialize_raw_parquet(ticker: str, data_dir: Path, outputs_dir: Path) -> int:
    tp = paths_for(ticker, data_dir, outputs_dir)
    txts = sorted(tp.raw_texts_dir.glob("Q*_*.txt"))
    if not txts:
        log.warning("[%s] no raw_texts to materialize.", ticker)
        return 0

    rows = []
    for txt_path in txts:
        period = txt_path.stem
        text = txt_path.read_text(encoding="utf-8")
        meta = earnings_row_for(ticker, period, data_dir) or {}
        rows.append({
            "ticker": ticker,
            "company": _company_for(ticker),
            "fiscal_year": int(meta.get("fiscal_year") or 0) or None,
            "fiscal_quarter": meta.get("fiscal_quarter") or period.split("_")[0],
            "period": period,
            "earnings_call_date": meta.get("earnings_call_date") or "",
            "earnings_call_time": meta.get("earnings_call_time") or "",
            "timezone": meta.get("timezone") or "America/New_York",
            "source_url": meta.get("source_url") or "",
            "source_name": meta.get("source_name") or "",
            "transcript_title": f"{ticker} {period} Earnings Call Transcript",
            "transcript_raw": text,
            "notes": "",
        })

    df = pd.DataFrame(rows)
    tp.transcripts_raw.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tp.transcripts_raw, index=False)
    df.to_csv(tp.transcripts_raw_csv, index=False)
    log.info("[%s] wrote raw parquet: %d row(s) -> %s",
             ticker, len(df), tp.transcripts_raw.name)
    return len(df)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--only", default=None,
                    help="Optional period filter, e.g. Q1_2026, to ingest a single file.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    ticker = args.ticker.upper()
    tp = ensure_ticker_dirs(ticker, data_dir, outputs_dir)

    sources = sorted(list(tp.raw_transcripts_dir.glob("*.pdf"))
                     + list(tp.raw_transcripts_dir.glob("*.txt")))
    if args.only:
        sources = [s for s in sources if period_from_filename(s) == args.only]
    if not sources:
        log.warning("[%s] No source files found in %s. Skipping.",
                    ticker, tp.raw_transcripts_dir)
        return 0

    results = []
    for src in sources:
        out = process_source_file(src, ticker, tp.raw_texts_dir, data_dir)
        if out is not None:
            results.append((src.name, out[0].name, out[1], out[2], out[3]))

    n_raw = materialize_raw_parquet(ticker, data_dir, outputs_dir)

    print(f"\n================ ingest_transcripts.py [{ticker}] summary ================")
    print(f"Source files processed:  {len(results)}")
    for src, dst, size, period, dt in results:
        print(f"  {src}  ->  {dst}  ({size:,} chars; date={dt or '?'})")
    print(f"Raw parquet rows:        {n_raw}")
    print(f"Output dir:              {tp.transcripts_raw.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
