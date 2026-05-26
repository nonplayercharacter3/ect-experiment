"""
Tiny env loader shared by other scripts.

Reads OPENAI_API_KEY (and any other vars) from:
  1) the current process environment, and
  2) a local `.env` file at the project root, if present.

The .env file is loaded with `python-dotenv` if available, otherwise a
small built-in parser is used. Existing environment variables are NEVER
overwritten, so `export OPENAI_API_KEY=...` always wins.

Nothing in this module ever prints the key.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"


def load_local_env(verbose: bool = False) -> bool:
    """Load .env if present. Returns True if a .env file was found."""
    if not ENV_FILE.exists():
        return False
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(ENV_FILE, override=False)
        if verbose:
            print(f"Loaded {ENV_FILE.name} via python-dotenv")
        return True
    except Exception:
        # Built-in fallback parser. Only handles KEY=VALUE lines, ignores
        # blank lines and # comments, strips surrounding single/double quotes.
        loaded = 0
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if (v.startswith("'") and v.endswith("'")) or (
                v.startswith('"') and v.endswith('"')
            ):
                v = v[1:-1]
            if k and k not in os.environ:
                os.environ[k] = v
                loaded += 1
        if verbose:
            print(f"Loaded {ENV_FILE.name} via built-in parser ({loaded} vars)")
        return True


def mask_key(key: str) -> str:
    """Return a masked version of a key safe to print in diagnostics."""
    if not key:
        return "<empty>"
    if len(key) <= 12:
        return "***"
    return f"{key[:6]}...{key[-4:]}"
