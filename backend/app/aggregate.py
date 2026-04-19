"""Combine heuristic sub-scores with Gemini sub-scores into a final virality score."""
from __future__ import annotations

from typing import Any

from . import gemini as gemini_mod


# Weights when Gemini IS available — Gemini judges the content itself, so it gets the most weight.
HYBRID_WEIGHTS = {
    "title_quality": 0.12,
    "tag_relevance": 0.07,
    "engagement_health": 0.12,
    "audience_traction": 0.10,
    "timing": 0.04,
    "description_quality": 0.05,
    # Gemini dimensions
    "hook_strength": 0.18,
    "pacing": 0.12,
    "content_quality": 0.09,
    "retention_risk": 0.06,
    "thumbnail_fit": 0.03,
    "topic_fit": 0.02,
}

# Weights when Gemini is NOT available — heuristics only. Audience traction + engagement dominate
# since they're the only signals that say "the market has reacted to this video".
HEURISTIC_ONLY_WEIGHTS = {
    "title_quality": 0.22,
    "tag_relevance": 0.13,
    "engagement_health": 0.25,
    "audience_traction": 0.22,
    "timing": 0.08,
    "description_quality": 0.10,
}


def _likelihood_label(score: float) -> str:
    if score >= 80:
        return "Very likely"
    if score >= 65:
        return "Likely"
    if score >= 50:
        return "Moderate"
    if score >= 35:
        return "Unlikely"
    return "Very unlikely"


def aggregate(heuristic: dict, gemini_result: dict | None) -> dict:
    """Produce the top-level virality score + a breakdown of every contributing sub-score."""
    using_gemini = bool(gemini_result) and any(
        isinstance((gemini_result.get(k) or {}).get("score"), (int, float))
        for k in ("hook_strength", "pacing", "content_quality", "retention_risk",
                  "thumbnail_fit", "topic_fit")
    )
    weights = HYBRID_WEIGHTS if using_gemini else HEURISTIC_ONLY_WEIGHTS

    sub_scores: dict[str, float] = {}
    for k in ("title_quality", "tag_relevance", "engagement_health", "audience_traction",
              "timing", "description_quality"):
        sub_scores[k] = float(heuristic[k]["score"])

    if using_gemini:
        for k in ("hook_strength", "pacing", "content_quality", "retention_risk",
                  "thumbnail_fit", "topic_fit"):
            item = (gemini_result or {}).get(k) or {}
            s = item.get("score")
            if isinstance(s, (int, float)):
                sub_scores[k] = float(s)

    # Weighted average over whichever keys we actually produced a score for.
    total_w = 0.0
    weighted = 0.0
    for k, s in sub_scores.items():
        w = weights.get(k, 0)
        if w > 0:
            weighted += s * w
            total_w += w
    virality_score = round(weighted / total_w, 1) if total_w > 0 else 50.0

    return {
        "virality_score": virality_score,
        "virality_label": _likelihood_label(virality_score),
        "used_gemini": using_gemini,
        "sub_scores": {k: round(v, 1) for k, v in sub_scores.items()},
        "weights_used": {k: weights[k] for k in sub_scores if k in weights},
    }
