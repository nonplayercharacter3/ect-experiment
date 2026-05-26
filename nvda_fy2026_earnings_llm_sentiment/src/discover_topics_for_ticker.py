"""
discover_topics_for_ticker.py
=============================

Asks the LLM to propose a company-specific topic taxonomy by sampling
the cleaned transcripts for one ticker.

Inputs:
    data/per_ticker/{TICKER}/transcripts_clean.parquet

Output:
    data/taxonomies/{TICKER}_topics.json

The discovered topics are merged with a fixed set of universal topics
(Guidance / Outlook, Margins / Profitability, Capital Allocation,
Macro / Demand, Regulation / Geopolitics, Other) so every taxonomy
has the same cross-company anchor topics.

Cache: if the taxonomy file already exists AND its mtime is at least
as new as the cleaned transcripts parquet, this script is a no-op.
Pass --force to regenerate.

Mock backend
------------
USE_MOCK_LLM=1 (env) makes this script invent a deterministic set of
~6 fake company-specific topics without calling OpenAI. Output is
tagged with model='mock' so a future real run can be detected.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env_loader import load_local_env, mask_key  # noqa: E402
from _paths import (  # noqa: E402
    ensure_ticker_dirs,
    taxonomies_dir,
    taxonomy_json_for,
)
from _config import UNIVERSAL_TOPICS  # noqa: E402


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("discover_topics")


LLM_MODEL = os.environ.get("NVDA_LLM_MODEL", "gpt-4o-mini")
WORDS_PER_QUARTER = 2000


# -----------------------------------------------------------------------------
# Sampling
# -----------------------------------------------------------------------------

def sample_text(clean_df: pd.DataFrame, words_per_quarter: int = WORDS_PER_QUARTER) -> str:
    chunks = []
    for _, row in clean_df.iterrows():
        period = row.get("period", "?")
        body = (row.get("prepared_remarks") or "")[:30000]
        if not body:
            body = (row.get("transcript_clean") or "")[:30000]
        words = body.split()
        snippet = " ".join(words[:words_per_quarter])
        chunks.append(f"--- {period} ---\n{snippet}\n")
    return "\n".join(chunks)


# -----------------------------------------------------------------------------
# LLM call
# -----------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a financial analyst building a topic taxonomy for one company's earnings calls.

You will see ~2,000 words from each of several quarterly earnings calls. List 8-12 RECURRING, company-specific topics that show up across multiple quarters. Topics should be specific to the company's products, business lines, customer segments, supply chain, regulatory exposure, or competitive dynamics — not generic boilerplate like "Q&A" or "Other".

DO NOT include any of these universal topics — they will be added automatically:
{universal_list}

Respond ONLY with valid JSON of this shape:
{{
  "topics": [
    {{
      "name": "Short Topic Name",
      "description": "1-sentence explanation of what falls under this topic.",
      "example_keywords": ["lowercase keyword", "another phrase"]
    }},
    ...
  ]
}}

Do not include markdown fences. Do not include any prose outside the JSON.
"""


def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(universal_list="\n".join(f"- {t}" for t in UNIVERSAL_TOPICS))


def call_openai(ticker: str, text_sample: str) -> dict:
    load_local_env(verbose=False)
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package not installed.") from exc
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")
    log.info("Calling %s with %s (sample=%d chars)",
             LLM_MODEL, mask_key(api_key), len(text_sample))
    client = OpenAI(api_key=api_key)
    user = (
        f"Company ticker: {ticker}\n\n"
        f"Earnings-call excerpts:\n{text_sample}\n\n"
        f"Return the JSON object only."
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or ""
    return _parse_json(raw)


def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"Could not parse JSON from LLM response: {raw[:200]!r}")


# -----------------------------------------------------------------------------
# Mock
# -----------------------------------------------------------------------------

_MOCK_BANKS = {
    "NVDA": [
        ("Data Center / AI", "GPUs for AI training and inference.", ["ai", "data center", "gpu", "inference"]),
        ("Networking", "Spectrum-X, InfiniBand, NVLink.", ["networking", "spectrum", "infiniband", "nvlink"]),
        ("Blackwell / Hopper / Rubin Product Cycle", "Generational product ramp.", ["blackwell", "hopper", "rubin"]),
        ("Gaming", "GeForce gaming GPUs.", ["gaming", "geforce"]),
        ("China / Export Controls", "H20, export rules.", ["china", "h20", "export controls"]),
        ("Cloud Service Providers / Hyperscalers", "AWS, Azure, GCP, Meta.", ["hyperscaler", "csp", "cloud service provider"]),
        ("Supply Chain / Capacity", "Wafer + CoWoS supply, lead times.", ["supply", "capacity", "cowos"]),
        ("Automotive / Robotics", "DRIVE, Isaac, Jetson.", ["automotive", "robotics", "drive"]),
    ],
    "AAPL": [
        ("iPhone", "iPhone revenue and unit demand.", ["iphone", "smartphone"]),
        ("Services", "App Store, iCloud, Apple TV+, advertising.", ["services", "app store", "icloud"]),
        ("Mac / iPad", "Mac and iPad product cycles.", ["mac", "ipad"]),
        ("Wearables / Home / Accessories", "Apple Watch, AirPods, HomePod.", ["wearables", "airpods", "apple watch"]),
        ("China / Greater China", "Greater China demand and policy.", ["china", "greater china"]),
        ("AI / Apple Intelligence", "On-device AI features.", ["apple intelligence", "ai"]),
    ],
    "MSFT": [
        ("Azure / Cloud", "Azure cloud growth and AI services.", ["azure", "cloud", "ai services"]),
        ("Microsoft 365 / Productivity", "Office 365, Copilot.", ["microsoft 365", "office", "copilot"]),
        ("Windows / PC", "Windows OEM, devices.", ["windows", "oem", "surface"]),
        ("Gaming / Xbox", "Xbox, Activision Blizzard.", ["xbox", "gaming", "activision"]),
        ("Capital Spending / Capex", "Datacenter capex for AI.", ["capex", "capital expenditure", "datacenter"]),
    ],
    "GOOGL": [
        ("Search / Advertising", "Google Search and ad revenue.", ["search", "advertising", "ads"]),
        ("YouTube", "YouTube ads and subscriptions.", ["youtube"]),
        ("Google Cloud", "Cloud platform and AI services.", ["google cloud", "gcp"]),
        ("AI / Gemini", "Gemini, AI infrastructure.", ["gemini", "ai"]),
        ("Hardware / Pixel", "Pixel phones and devices.", ["pixel", "hardware"]),
    ],
    "META": [
        ("Family of Apps", "Facebook, Instagram, WhatsApp, Threads.", ["family of apps", "instagram", "whatsapp"]),
        ("Reality Labs", "VR/AR hardware and metaverse.", ["reality labs", "metaverse", "vr"]),
        ("Advertising", "Ad pricing and impressions.", ["advertising", "ads"]),
        ("AI Infrastructure", "Llama, AI datacenter spend.", ["llama", "ai", "infrastructure"]),
    ],
    "AMZN": [
        ("AWS", "Amazon Web Services growth.", ["aws", "amazon web services"]),
        ("North America Retail", "NA online stores and 3P.", ["north america", "retail", "3p"]),
        ("International Retail", "International segments.", ["international"]),
        ("Advertising", "Ad services on Amazon properties.", ["advertising", "ads"]),
        ("Prime / Subscriptions", "Prime membership and benefits.", ["prime", "subscriptions"]),
    ],
}


def mock_discover(ticker: str) -> dict:
    bank = _MOCK_BANKS.get(ticker.upper(), [
        (f"{ticker.upper()} Segment A", "Mock company-specific topic A.", ["segment a"]),
        (f"{ticker.upper()} Segment B", "Mock company-specific topic B.", ["segment b"]),
        (f"{ticker.upper()} Segment C", "Mock company-specific topic C.", ["segment c"]),
    ])
    return {
        "topics": [
            {"name": n, "description": d, "example_keywords": k}
            for n, d, k in bank
        ]
    }


# -----------------------------------------------------------------------------
# Merge + save
# -----------------------------------------------------------------------------

def merge_universal(discovered: list[dict]) -> list[dict]:
    """Ensure every UNIVERSAL_TOPICS entry is present, deduping by lowercased name."""
    by_name = {}
    for t in discovered:
        nm = str(t.get("name") or "").strip()
        if not nm:
            continue
        by_name[nm.lower()] = {
            "name": nm,
            "description": str(t.get("description") or ""),
            "example_keywords": [str(k).lower() for k in (t.get("example_keywords") or [])],
        }
    for nm in UNIVERSAL_TOPICS:
        if nm.lower() not in by_name:
            by_name[nm.lower()] = {
                "name": nm,
                "description": f"Universal topic: {nm}.",
                "example_keywords": [],
            }
    return list(by_name.values())


def collect_short_turn_keywords(topics: list[dict]) -> list[str]:
    seen = set()
    out = []
    for t in topics:
        for k in t.get("example_keywords") or []:
            kk = str(k).lower().strip()
            if kk and kk not in seen:
                seen.add(kk)
                out.append(kk)
    return out


def save_taxonomy(ticker: str, model_label: str, topics: list[dict]) -> Path:
    taxonomies_dir().mkdir(parents=True, exist_ok=True)
    out = {
        "ticker": ticker.upper(),
        "discovered_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": model_label,
        "topics": topics,
        "universal_topics": list(UNIVERSAL_TOPICS),
        "short_turn_keywords": collect_short_turn_keywords(topics),
    }
    path = taxonomy_json_for(ticker)
    path.write_text(json.dumps(out, indent=2))
    return path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="NVDA")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--force", action="store_true",
                    help="Regenerate taxonomy even if a fresh one already exists.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    ticker = args.ticker.upper()
    tp = ensure_ticker_dirs(ticker, data_dir, outputs_dir)
    use_mock = os.environ.get("USE_MOCK_LLM", "").strip() in {"1", "true", "True"}

    if not tp.transcripts_clean.exists():
        log.warning("[%s] transcripts_clean.parquet missing; cannot discover topics. "
                    "Run clean_and_split first.", ticker)
        return 0  # not fatal — caller can decide

    tx_path = taxonomy_json_for(ticker, data_dir)
    if tx_path.exists() and not args.force:
        # Cache: if taxonomy is at least as new as cleaned transcripts, skip.
        if tx_path.stat().st_mtime >= tp.transcripts_clean.stat().st_mtime:
            log.info("[%s] Taxonomy %s is fresh — skipping discovery.",
                     ticker, tx_path.name)
            return 0
        log.info("[%s] Transcripts are newer than taxonomy — rediscovering.", ticker)

    clean = pd.read_parquet(tp.transcripts_clean)
    log.info("[%s] Sampling %d quarters for topic discovery.", ticker, len(clean))
    sample = sample_text(clean)

    if use_mock:
        log.info("[%s] USE_MOCK_LLM=1 — running deterministic mock discovery.", ticker)
        payload = mock_discover(ticker)
        model_label = "mock"
    else:
        try:
            payload = call_openai(ticker, sample)
            model_label = LLM_MODEL
        except Exception as exc:
            log.error("[%s] LLM discovery failed: %s", ticker, exc)
            log.error("Set USE_MOCK_LLM=1 to bypass, or seed %s manually.", tx_path)
            return 1

    discovered = payload.get("topics") or []
    if not discovered:
        log.error("[%s] LLM returned 0 topics — aborting.", ticker)
        return 1

    merged = merge_universal(discovered)
    out_path = save_taxonomy(ticker, model_label, merged)
    log.info("[%s] Wrote %d topics -> %s", ticker, len(merged), out_path)

    print(f"\n============ discover_topics_for_ticker [{ticker}] summary ============")
    print(f"Model:    {model_label}")
    print(f"Topics:   {len(merged)} (incl. {len(UNIVERSAL_TOPICS)} universal)")
    print(f"Output:   {out_path}")
    print("Topics discovered:")
    for t in merged:
        print(f"  - {t['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
