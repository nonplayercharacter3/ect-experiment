"""
check_openai_access.py
======================

Quick pre-flight: verifies that OPENAI_API_KEY is set and that we can
make a real round trip to the OpenAI API. Costs ~1 token and stops
immediately. Run this once before kicking off the full LLM stage.

Exits 0 on success, 1 on any failure.

Usage:
    python src/check_openai_access.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Make sibling helper importable without "src." prefix
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env_loader import load_local_env, mask_key  # noqa: E402


def main() -> int:
    load_local_env(verbose=True)

    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        print("FAIL: OPENAI_API_KEY is not set.")
        print()
        print("Fix one of these ways:")
        print("  1) export OPENAI_API_KEY='sk-...'    (in this shell)")
        print("  2) cp .env.example .env  and edit .env to set the key")
        return 1

    print(f"OPENAI_API_KEY found ({mask_key(key)}, length {len(key)})")

    try:
        from openai import OpenAI
    except ImportError:
        print("FAIL: the `openai` package is not installed.")
        print("Run:  pip install -r requirements.txt")
        return 1

    model = os.environ.get("NVDA_LLM_MODEL", "gpt-4o-mini")
    print(f"Sending a 1-token ping to model {model!r}...")
    try:
        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=4,
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
        )
    except Exception as exc:
        print(f"FAIL: OpenAI API call errored: {type(exc).__name__}: {exc}")
        return 1

    text = (resp.choices[0].message.content or "").strip()
    print(f"OK — model responded with: {text!r}")
    if "OK" not in text.upper():
        print("(model didn't say OK; the call still succeeded, so the key is fine)")
    print()
    print("You're good to run:  python src/llm_segment_nvda_topics.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
