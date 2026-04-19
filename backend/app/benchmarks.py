"""Load and access the precomputed benchmarks JSON.

Benchmarks are produced by ``backend/build_benchmarks.py`` and cached in memory for the API
process. If a video's category is missing from the benchmarks, we fall back to the ``global``
block so scoring still works.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_BENCHMARKS_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmarks.json"
_cache: dict[str, Any] | None = None


def load() -> dict[str, Any]:
    global _cache
    if _cache is None:
        if not _BENCHMARKS_PATH.exists():
            raise FileNotFoundError(
                f"Benchmarks file not found at {_BENCHMARKS_PATH}. "
                "Run `python backend/build_benchmarks.py` first."
            )
        _cache = json.loads(_BENCHMARKS_PATH.read_text())
    return _cache


def for_category(category_id: int | None) -> tuple[dict[str, Any], str]:
    """Return (block, resolved_label). Falls back to the global block if the category is unknown."""
    data = load()
    if category_id is not None:
        block = data.get("by_category", {}).get(str(int(category_id)))
        if block is not None:
            return block, block.get("category_name", str(category_id))
    return data["global"], "All categories"


def category_name(category_id: int | None) -> str | None:
    data = load()
    return data.get("category_names", {}).get(str(category_id)) if category_id is not None else None
