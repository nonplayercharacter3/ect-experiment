"""
llm_segment_topics.py
=====================

Per-ticker LLM topic labeling.

Loads taxonomy dynamically from data/taxonomies/{TICKER}_topics.json
(produced by discover_topics_for_ticker.py).

Reads:
    data/per_ticker/{TICKER}/speaker_turns.parquet

Writes:
    data/per_ticker/{TICKER}/llm_labeled_turns.parquet (+ .csv)

Resumable via row_id. USE_MOCK_LLM=1 (env) for offline deterministic labels.
NVDA_LLM_MODEL env var sets the OpenAI model id.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env_loader import load_local_env, mask_key  # noqa: E402
from _paths import ensure_ticker_dirs  # noqa: E402
from _config import (  # noqa: E402
    require_taxonomy,
    taxonomy_short_turn_keywords,
)


LLM_MODEL = os.environ.get("NVDA_LLM_MODEL", "gpt-4o-mini")
RUN_SAMPLE_ONLY = False
SAMPLE_SIZE = 50
TEMPERATURE = 0
SAVE_EVERY_N_ROWS = 10
MIN_WORD_COUNT = 15
LABEL_QA_ONLY = False


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("llm_segment")


# -----------------------------------------------------------------------------
# Prompt
# -----------------------------------------------------------------------------

def build_system_prompt(ticker: str, taxonomy: dict) -> str:
    topic_lines = []
    for t in taxonomy.get("topics", []):
        nm = t["name"]
        desc = t.get("description") or ""
        if desc:
            topic_lines.append(f"- {nm}: {desc}")
        else:
            topic_lines.append(f"- {nm}")
    return f"""You are labeling a {ticker} earnings-call speaker turn.

Only label the provided text. Use the {ticker}-specific topic taxonomy below.
Avoid "Other" unless no topic reasonably applies.

Use "mixed" when there are both positive and negative implications. If the text
expresses concern, caution, downside risk, pressure, capacity constraints,
regulatory friction, or uncertainty, reflect that in risk_intensity_score and
uncertainty_score.

Return only valid JSON. Do not include markdown. Do not wrap in code fences.

{ticker} topic taxonomy:
""" + "\n".join(topic_lines) + """

Schema (all fields required):
{
  "primary_topic": string,
  "secondary_topics": list[string],
  "company_business_line": string or null,
  "business_issue": string,
  "sentiment_label": "positive" | "neutral" | "negative" | "mixed",
  "sentiment_score": float,
  "confidence_score": float,
  "uncertainty_score": float,
  "defensiveness_score": float,
  "analyst_pressure_score": float,
  "risk_intensity_score": float,
  "guidance_strength_score": float,
  "topic_confidence": "high" | "medium" | "low",
  "short_reason": string
}
"""


def build_user_prompt(speaker: str, section: str, turn_text: str) -> str:
    return (
        f"Speaker: {speaker}\n"
        f"Section: {section}\n"
        f"Speaker turn text:\n\"\"\"\n{turn_text}\n\"\"\"\n\n"
        f"Return the JSON object only."
    )


# -----------------------------------------------------------------------------
# OpenAI client
# -----------------------------------------------------------------------------

def get_openai_client():
    load_local_env(verbose=False)
    try:
        from openai import OpenAI
    except ImportError:
        log.error("openai package not installed. Run: pip install -r requirements.txt")
        return None
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    log.info("Using OpenAI key %s (model=%s)", mask_key(api_key), LLM_MODEL)
    return OpenAI(api_key=api_key)


def call_openai(client, system: str, user: str) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content or ""


# -----------------------------------------------------------------------------
# JSON parsing
# -----------------------------------------------------------------------------

REQUIRED_KEYS = [
    "primary_topic", "secondary_topics", "company_business_line",
    "business_issue", "sentiment_label", "sentiment_score",
    "confidence_score", "uncertainty_score", "defensiveness_score",
    "analyst_pressure_score", "risk_intensity_score", "guidance_strength_score",
    "topic_confidence", "short_reason",
]


def parse_json_strict(raw: str) -> Optional[dict]:
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def normalize_label_payload(d: dict, valid_topics: set[str]) -> dict:
    out: dict[str, Any] = {}
    pt = str(d.get("primary_topic") or "Other")
    # Snap to the closest taxonomy name (case-insensitive) if possible.
    if valid_topics:
        lc = {t.lower(): t for t in valid_topics}
        pt = lc.get(pt.lower(), pt)
    out["primary_topic"] = pt

    sec = d.get("secondary_topics") or []
    if isinstance(sec, str):
        sec = [sec]
    out["secondary_topics"] = [str(x) for x in sec]
    bl = d.get("company_business_line") or d.get("nvidia_business_line")
    out["company_business_line"] = str(bl) if bl is not None else None
    out["business_issue"] = str(d.get("business_issue") or "")

    label = str(d.get("sentiment_label") or "neutral").lower()
    if label not in {"positive", "neutral", "negative", "mixed"}:
        label = "neutral"
    out["sentiment_label"] = label

    def f(name: str, lo: float, hi: float, default: float) -> float:
        try:
            v = float(d.get(name, default))
        except Exception:
            v = default
        return max(lo, min(hi, v))

    out["sentiment_score"] = f("sentiment_score", -1.0, 1.0, 0.0)
    out["confidence_score"] = f("confidence_score", 0.0, 1.0, 0.5)
    out["uncertainty_score"] = f("uncertainty_score", 0.0, 1.0, 0.0)
    out["defensiveness_score"] = f("defensiveness_score", 0.0, 1.0, 0.0)
    out["analyst_pressure_score"] = f("analyst_pressure_score", 0.0, 1.0, 0.0)
    out["risk_intensity_score"] = f("risk_intensity_score", 0.0, 1.0, 0.0)
    out["guidance_strength_score"] = f("guidance_strength_score", 0.0, 1.0, 0.0)
    tc = str(d.get("topic_confidence") or "medium").lower()
    if tc not in {"high", "medium", "low"}:
        tc = "medium"
    out["topic_confidence"] = tc
    out["short_reason"] = str(d.get("short_reason") or "")
    return out


# -----------------------------------------------------------------------------
# Mock LLM
# -----------------------------------------------------------------------------

def mock_label(text: str, topics: list[dict]) -> dict:
    """Keyword-driven deterministic labels."""
    t = text.lower()
    rng = random.Random(hash(text) & 0xFFFFFFFF)

    primary = "Other"
    for entry in topics:
        kws = [str(k).lower() for k in (entry.get("example_keywords") or [])]
        for kw in kws:
            if kw and kw in t:
                primary = entry["name"]
                break
        if primary != "Other":
            break

    pos_words = ("growth", "record", "strong", "excellent", "exceed",
                 "outstanding", "accelerate", "demand")
    neg_words = ("decline", "pressure", "restriction", "risk", "headwind",
                 "constraint", "weak", "soft", "uncertain")
    pos_hits = sum(t.count(w) for w in pos_words)
    neg_hits = sum(t.count(w) for w in neg_words)

    if pos_hits == 0 and neg_hits == 0:
        label, score = "neutral", 0.0
    elif pos_hits > neg_hits * 1.5:
        label, score = "positive", min(0.8, 0.2 + 0.1 * pos_hits)
    elif neg_hits > pos_hits * 1.5:
        label, score = "negative", -min(0.8, 0.2 + 0.1 * neg_hits)
    elif pos_hits > 0 and neg_hits > 0:
        label, score = "mixed", 0.0
    else:
        label, score = "neutral", 0.0

    return {
        "primary_topic": primary,
        "secondary_topics": [],
        "company_business_line": primary.split(" / ")[0],
        "business_issue": "(mock) " + primary,
        "sentiment_label": label,
        "sentiment_score": score,
        "confidence_score": 0.6,
        "uncertainty_score": min(1.0, 0.1 + 0.15 * neg_hits),
        "defensiveness_score": min(1.0, 0.05 * neg_hits),
        "analyst_pressure_score": 0.3 if "?" in text else 0.05,
        "risk_intensity_score": min(1.0, 0.15 * neg_hits),
        "guidance_strength_score": (
            0.4 if "guidance" in t or "outlook" in t else 0.1
        ),
        "topic_confidence": "medium",
        "short_reason": "mock labeler",
    }


# -----------------------------------------------------------------------------
# Filtering
# -----------------------------------------------------------------------------

def make_keep_turn(short_turn_keywords: list[str]):
    def keep(row: pd.Series) -> bool:
        speaker = str(row.get("speaker") or "").lower()
        if "operator" in speaker:
            return False
        if LABEL_QA_ONLY and row.get("section") != "qa":
            return False
        wc = int(row.get("turn_word_count") or 0)
        if wc >= MIN_WORD_COUNT:
            return True
        text_lower = str(row.get("turn_text") or "").lower()
        return any(k in text_lower for k in short_turn_keywords)
    return keep


# -----------------------------------------------------------------------------
# Checkpoint I/O
# -----------------------------------------------------------------------------

def backup_existing(path: Path) -> None:
    if path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_suffix(path.suffix + f".bak_{ts}")
        shutil.copy2(path, backup)
        log.info("Backed up %s -> %s", path.name, backup.name)


def save_progress(df: pd.DataFrame, out_parquet: Path, out_csv: Path) -> None:
    backup_existing(out_parquet)
    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)


def write_progress_summary(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        out_path.write_text("No labels yet.\n")
        return
    ok = int(df["llm_parse_success"].sum()) if "llm_parse_success" in df else 0
    fail = len(df) - ok
    by_topic = df.get("primary_topic", pd.Series(dtype=str)).value_counts()
    lines = [
        f"Total rows:        {len(df)}",
        f"Successful rows:   {ok}",
        f"Failed rows:       {fail}",
        f"Generated at:      {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Topic distribution:",
    ]
    for topic, count in by_topic.items():
        lines.append(f"  {topic:50s} {count}")
    out_path.write_text("\n".join(lines))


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
    use_mock = os.environ.get("USE_MOCK_LLM", "").strip() in {"1", "true", "True"}

    if not tp.speaker_turns.exists():
        log.error("[%s] Input not found: %s", ticker, tp.speaker_turns)
        log.error("Run:  python src/clean_and_split_transcripts.py --ticker %s", ticker)
        return 1

    try:
        taxonomy = require_taxonomy(ticker, data_dir)
    except FileNotFoundError as exc:
        log.error("[%s] %s", ticker, exc)
        return 1

    valid_topics = {str(t["name"]) for t in taxonomy.get("topics", [])}
    short_turn_kws = taxonomy_short_turn_keywords(ticker, data_dir)
    system_prompt = build_system_prompt(ticker, taxonomy)

    turns = pd.read_parquet(tp.speaker_turns)
    log.info("[%s] Loaded %d speaker turns.", ticker, len(turns))

    keep_turn = make_keep_turn(short_turn_kws)
    keep_mask = turns.apply(keep_turn, axis=1)
    work = turns.loc[keep_mask].copy()
    log.info("[%s] After filtering: %d turns.", ticker, len(work))

    if RUN_SAMPLE_ONLY and len(work) > SAMPLE_SIZE:
        work = work.sort_values(["period", "section", "original_index"]).head(SAMPLE_SIZE)
        log.info("[%s] RUN_SAMPLE_ONLY -> %d rows", ticker, len(work))

    current_backend = "mock" if use_mock else LLM_MODEL
    out_parquet = tp.llm_labeled_turns
    out_csv = tp.llm_labeled_turns_csv

    if out_parquet.exists():
        existing = pd.read_parquet(out_parquet)
        log.info("[%s] Loaded %d existing LLM rows.", ticker, len(existing))
    else:
        existing = pd.DataFrame()

    if not existing.empty:
        if "llm_backend" not in existing.columns:
            existing["llm_backend"] = "unknown"
        current_ids = set(turns["row_id"])
        stale_mask = ~existing["row_id"].isin(current_ids)
        if stale_mask.any():
            log.info("[%s] GC %d stale rows.", ticker, int(stale_mask.sum()))
            existing = existing.loc[~stale_mask].copy()

        same_backend = existing["llm_backend"].astype(str) == current_backend
        done_ids = set(
            existing.loc[
                (existing.get("llm_parse_success", False) == True) & same_backend,
                "row_id",
            ]
        )
        log.info("[%s] Skipping %d rows already done by backend=%s.",
                 ticker, len(done_ids), current_backend)
        work = work[~work["row_id"].isin(done_ids)]

    if work.empty:
        log.info("[%s] Nothing to label.", ticker)
        write_progress_summary(existing, tp.outputs_dir / "llm_labeling_progress_summary.txt")
        return 0

    client = None
    if not use_mock:
        client = get_openai_client()
        if client is None:
            log.error("[%s] OPENAI_API_KEY not set.", ticker)
            log.error("Either export OPENAI_API_KEY or run with USE_MOCK_LLM=1.")
            return 1

    accumulated = existing.copy() if not existing.empty else pd.DataFrame()
    new_rows: list[dict] = []
    failures: list[dict] = []

    for i, (_, row) in enumerate(work.iterrows(), start=1):
        base = row.to_dict()
        label_payload = None
        raw_text = ""
        err_msg = ""
        ok = False
        try:
            if use_mock:
                payload = mock_label(row["turn_text"], taxonomy.get("topics", []))
                raw_text = json.dumps(payload)
                label_payload = normalize_label_payload(payload, valid_topics)
                ok = True
            else:
                user_msg = build_user_prompt(row["speaker"], row["section"], row["turn_text"])
                raw_text = call_openai(client, system_prompt, user_msg)
                parsed = parse_json_strict(raw_text)
                if parsed is None:
                    log.warning("[%s] JSON parse failed, retrying...", row["row_id"])
                    time.sleep(1.0)
                    raw_text = call_openai(client, system_prompt, user_msg)
                    parsed = parse_json_strict(raw_text)
                if parsed is None:
                    raise ValueError("LLM did not return parseable JSON after retry")
                missing = [k for k in REQUIRED_KEYS if k not in parsed]
                if missing:
                    log.warning("[%s] missing keys %s — filling defaults",
                                row["row_id"], missing)
                label_payload = normalize_label_payload(parsed, valid_topics)
                ok = True
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log.warning("[%s] failed: %s", row["row_id"], err_msg)

        out_row = {
            **base,
            "llm_backend": current_backend,
            "llm_raw_response": raw_text,
            "llm_parse_success": ok,
            "llm_error_message": err_msg,
        }
        if label_payload:
            out_row.update(label_payload)
            out_row["secondary_topics"] = json.dumps(label_payload["secondary_topics"])
        else:
            failures.append({"row_id": row["row_id"], "error": err_msg})

        new_rows.append(out_row)

        if i % SAVE_EVERY_N_ROWS == 0:
            chunk = pd.concat([accumulated, pd.DataFrame(new_rows)], ignore_index=True)
            chunk = chunk.drop_duplicates(subset=["row_id"], keep="last")
            save_progress(chunk, out_parquet, out_csv)
            log.info("[checkpoint] %d total rows.", len(chunk))

    final = pd.concat([accumulated, pd.DataFrame(new_rows)], ignore_index=True)
    final = final.drop_duplicates(subset=["row_id"], keep="last")
    save_progress(final, out_parquet, out_csv)

    write_progress_summary(final, tp.outputs_dir / "llm_labeling_progress_summary.txt")
    if failures:
        failed_csv = tp.outputs_dir / "llm_labeling_failed_rows.csv"
        pd.DataFrame(failures).to_csv(failed_csv, index=False)

    print(f"\n================ llm_segment_topics [{ticker}] summary ================")
    print(f"Backend:                  {'MOCK' if use_mock else LLM_MODEL}")
    print(f"Total labeled rows now:   {len(final)}")
    print(f"Labeled this run:         {len(new_rows)}")
    print(f"Failures this run:        {len(failures)}")
    print(f"Output:                   {out_parquet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
