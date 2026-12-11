"""Shared Cyberwave client helper for the scene scripts.

The API key is read only from the ``CYBERWAVE_API_KEY`` environment
variable. No token file or key is stored in this repository.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "scene_config.json"
ASSETS_DIR = ROOT / "assets"
ARTIFACTS_DIR = ROOT / "artifacts"


def load_scene() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def client(**kw):
    key = os.environ.get("CYBERWAVE_API_KEY", "").strip()
    if not key:
        print("Set CYBERWAVE_API_KEY before running this script.", file=sys.stderr)
        raise SystemExit(1)
    from cyberwave import Cyberwave

    # No workspace id: passing one made the SO-101 catalog asset resolve as "not found".
    return Cyberwave(api_key=key, **kw)
