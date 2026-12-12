"""Load the literature pattern knowledge base (patterns.yaml)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PATH = Path(__file__).with_name("patterns.yaml")


@lru_cache(maxsize=1)
def load_patterns() -> dict:
    with open(PATH, "rb") as f:
        return yaml.safe_load(f)
