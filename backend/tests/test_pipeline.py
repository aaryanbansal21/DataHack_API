"""Pipeline smoke test — feeds mock yt-dlp metadata through the heuristic scorer + aggregator
so we can validate the logic without needing network access to YouTube or Gemini.

Run from the backend/ folder:
    python3 -m tests.test_pipeline
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# allow "python3 -m tests.test_pipeline" from backend/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import aggregate, benchmarks, scorer  # noqa: E402


# --- Mock metadata fixtures ------------------------------------------------

# Shaped like the dict returned by app.youtube.fetch_metadata()
STRONG_VIDEO = {
    "video_id": "mock_strong",
    "title": "Mortal Kombat II | Official Trailer 2 (2026)",
    "description": ("The wait is almost over! Mortal Kombat II arrives in theaters May 8. "
                    "#MortalKombatMovie #FilmedForIMAX\n\n"
                    "From New Line Cinema comes the latest high-stakes installment in the "
                    "blockbuster video game franchise."),
    "channel_title": "Warner Bros. Pictures",
    "channel_id": "UCjmJDM5pRKbUlVIzDYYWb6g",
    "tags": ["trailer", "movie", "official trailer", "mortal kombat", "warner bros",
             "2026", "action", "fantasy", "film"],
    "category_id": 24,  # Entertainment
    "category_name": "Entertainment",
    "views": 3_200_000,
    "likes": 95_000,
    "comments": 5_800,
    "publish_time": "2026-02-25T18:01:17+00:00",
    "duration_seconds": 135,
    "thumbnail_url": "https://i.ytimg.com/vi/mock_strong/maxresdefault.jpg",
}

WEAK_VIDEO = {
    "video_id": "mock_weak",
    "title": "untitled clip",
    "description": "",
    "channel_title": "Random Creator",
    "channel_id": "UCxxxxxxxxxxxxxxxxxxxxxx",
    "tags": [],
    "category_id": 22,  # People & Blogs
    "category_name": "People & Blogs",
    "views": 412,
    "likes": 3,
    "comments": 0,
    "publish_time": "2026-04-10T04:17:00+00:00",  # 04:00 UTC — off-peak
    "duration_seconds": 42,
    "thumbnail_url": None,
}

# A synthetic Gemini result so we can test the hybrid aggregation path.
MOCK_GEMINI = {
    "hook_strength": {"score": 82, "reason": "Opens on a tight fight choreography shot with quick cuts."},
    "pacing": {"score": 75, "reason": "Trailer cuts accelerate through the middle third."},
    "content_quality": {"score": 88, "reason": "Blockbuster-grade VFX and sound design."},
    "retention_risk": {"score": 78, "reason": "Mid-trailer dialogue lull could drop casual viewers."},
    "thumbnail_fit": {"score": 85, "reason": "Thumbnail features the main antagonist, matches payoff."},
    "topic_fit": {"score": 90, "reason": "Gaming-adaptation trailers are a high-performing niche in 2026."},
    "summary": "An official theatrical trailer for Mortal Kombat II, focused on the rivalry arc and fight set-pieces.",
    "top_strengths": ["strong opening shot", "established IP", "clear release date callout"],
    "top_weaknesses": ["mid-trailer lull", "over-long tag list"],
    "suggested_improvements": [
        "Tighten the middle 20s by cutting the exposition shots.",
        "Add a 3-second teaser of an unseen character to drive curiosity.",
        "Pin a comment asking which fighter viewers want to see next.",
    ],
}


def _print_result(label: str, resp: dict) -> None:
    print(f"\n=== {label} ===")
    print(f"score: {resp['virality_score']}  ({resp['virality_label']})  used_gemini={resp['used_gemini']}")
    print("sub_scores:")
    for k, v in resp["sub_scores"].items():
        print(f"  {k:24s} {v}")


def run_case(metadata: dict, gemini_result: dict | None) -> dict:
    block, label = benchmarks.for_category(metadata.get("category_id"))
    heuristic = scorer.score_all(metadata, block)
    agg = aggregate.aggregate(heuristic, gemini_result)

    # Flatten insights & suggestions like the API does
    insights = []
    for key in ("title_quality", "tag_relevance", "engagement_health",
                "audience_traction", "timing", "description_quality"):
        insights.extend(heuristic[key].get("evidence", []))
    if gemini_result:
        for key in ("hook_strength", "pacing", "content_quality", "retention_risk",
                    "thumbnail_fit", "topic_fit"):
            item = gemini_result.get(key) or {}
            if item.get("reason"):
                insights.append(f"[Gemini · {key}] {item['reason']}")
    suggestions = scorer.build_suggestions(heuristic, metadata, block)
    return {
        "virality_score": agg["virality_score"],
        "virality_label": agg["virality_label"],
        "used_gemini": agg["used_gemini"],
        "sub_scores": agg["sub_scores"],
        "insights": insights,
        "suggestions": suggestions,
        "category_resolved": label,
    }


def main() -> None:
    print("Loaded benchmarks:", benchmarks.load().get("source_rows"), "rows",
          "| categories:", len(benchmarks.load().get("by_category") or {}))

    # Strong video, heuristic only
    strong_h = run_case(STRONG_VIDEO, None)
    _print_result("STRONG video (heuristic only)", strong_h)

    # Strong video, hybrid with Gemini
    strong_hybrid = run_case(STRONG_VIDEO, MOCK_GEMINI)
    _print_result("STRONG video (hybrid with Gemini)", strong_hybrid)

    # Weak video, heuristic only
    weak_h = run_case(WEAK_VIDEO, None)
    _print_result("WEAK video (heuristic only)", weak_h)

    # Sanity assertions
    assert strong_h["virality_score"] > weak_h["virality_score"], \
        "strong video should score higher than weak video"
    assert strong_hybrid["used_gemini"] is True
    assert strong_h["used_gemini"] is False
    # Label matches score band
    for case in (strong_h, strong_hybrid, weak_h):
        band = case["virality_label"]
        assert band in {"Very likely", "Likely", "Moderate", "Unlikely", "Very unlikely"}

    # Save a sample hybrid response to disk for the frontend team
    sample_path = Path(__file__).resolve().parents[1] / "sample_response.json"
    sample_payload = {
        "video_id": STRONG_VIDEO["video_id"],
        "url": f"https://www.youtube.com/watch?v={STRONG_VIDEO['video_id']}",
        "metadata": {k: STRONG_VIDEO[k] for k in
                     ("title", "channel_title", "publish_time", "duration_seconds",
                      "views", "likes", "comments", "thumbnail_url")},
        "category": {"id": STRONG_VIDEO["category_id"], "name": strong_hybrid["category_resolved"]},
        **strong_hybrid,
    }
    sample_path.write_text(json.dumps(sample_payload, indent=2, default=str))
    print(f"\nWrote sample response to {sample_path}")
    print("\nAll assertions passed ✓")


if __name__ == "__main__":
    main()
