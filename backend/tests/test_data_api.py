"""Offline test for the YouTube Data API v3 backend.

Network egress is blocked in CI/sandbox, so we monkey-patch ``urlopen`` with a fixture that
returns a canned JSON payload shaped like a real API response. This verifies:

  - the Data API path is picked when YOUTUBE_API_KEY is set
  - ISO 8601 duration parsing
  - tags=None (missing from API response) is preserved, not coerced to []
  - the scorer handles tags=None without penalising the creator
  - the full pipeline still produces a sane virality score

Run: python3 -m tests.test_data_api
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import aggregate, benchmarks, scorer, youtube  # noqa: E402


# A real-shaped videos.list response. Tags field deliberately absent — that's what YouTube
# returns to any caller who doesn't own the video.
SAMPLE_API_RESPONSE = {
    "kind": "youtube#videoListResponse",
    "items": [{
        "kind": "youtube#video",
        "id": "b24oG7qCwp4",
        "snippet": {
            "publishedAt": "2026-02-25T18:01:17Z",
            "channelId": "UCjmJDM5pRKbUlVIzDYYWb6g",
            "title": "Mortal Kombat II | Official Trailer 2",
            "description": "The wait is almost over! Mortal Kombat II arrives in theaters May 8. #MortalKombatMovie",
            "thumbnails": {
                "maxres": {"url": "https://i.ytimg.com/vi/b24oG7qCwp4/maxresdefault.jpg"},
                "high": {"url": "https://i.ytimg.com/vi/b24oG7qCwp4/hqdefault.jpg"},
            },
            "channelTitle": "Warner Bros. Pictures",
            "categoryId": "24",
            "liveBroadcastContent": "none",
        },
        "contentDetails": {
            "duration": "PT2M15S",
            "dimension": "2d",
            "definition": "hd",
        },
        "statistics": {
            "viewCount": "3779274",
            "likeCount": "100768",
            "commentCount": "5967",
        },
        "status": {"privacyStatus": "public"},
    }],
    "pageInfo": {"totalResults": 1, "resultsPerPage": 1},
}


class FakeResponse:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def read(self):
        return self._buf.read()


def fake_urlopen(req, timeout=None):  # noqa: ARG001
    # Sanity-check the request URL shape
    url = req.full_url if hasattr(req, "full_url") else req
    assert "youtube/v3/videos" in url, f"unexpected URL: {url}"
    assert "key=TEST_KEY" in url, "API key should be in query string"
    assert "id=b24oG7qCwp4" in url, "video id should be in query string"
    return FakeResponse(SAMPLE_API_RESPONSE)


def main() -> None:
    # --- duration parser ---
    assert youtube._parse_iso8601_duration("PT2M15S") == 135
    assert youtube._parse_iso8601_duration("PT1H2M3S") == 3723
    assert youtube._parse_iso8601_duration("PT42S") == 42
    assert youtube._parse_iso8601_duration("PT") == 0
    assert youtube._parse_iso8601_duration(None) == 0
    print("ISO 8601 duration parser OK")

    # --- fetch_metadata picks the API path when key is set ---
    with mock.patch.dict(os.environ, {"YOUTUBE_API_KEY": "TEST_KEY"}, clear=False), \
         mock.patch.object(youtube, "urlopen", side_effect=fake_urlopen):
        md = youtube.fetch_metadata("https://www.youtube.com/watch?v=b24oG7qCwp4")

    assert md["source"] == "youtube_data_api", f"expected data-api source, got {md['source']}"
    assert md["video_id"] == "b24oG7qCwp4"
    assert md["title"] == "Mortal Kombat II | Official Trailer 2"
    assert md["category_id"] == 24
    assert md["category_name"] == "Entertainment"
    assert md["views"] == 3779274
    assert md["likes"] == 100768
    assert md["comments"] == 5967
    assert md["duration_seconds"] == 135
    assert md["tags"] is None, "tags should be None when Data API doesn't return them"
    assert md["thumbnail_url"].endswith("maxresdefault.jpg")
    assert md["publish_time"] == "2026-02-25T18:01:17Z"
    print("Data API fetcher parses the response correctly")

    # --- scorer handles tags=None as neutral ---
    block, label = benchmarks.for_category(md["category_id"])
    h = scorer.score_all(md, block)
    assert h["tag_relevance"]["sub"].get("unavailable") is True
    assert 55 <= h["tag_relevance"]["score"] <= 65, \
        f"tag score should be neutral ~60 when unavailable, got {h['tag_relevance']['score']}"
    print(f"tag_relevance neutral score when unavailable: {h['tag_relevance']['score']}")

    # --- full pipeline still produces a sensible virality score ---
    agg = aggregate.aggregate(h, None)
    print(f"Full pipeline virality_score: {agg['virality_score']} ({agg['virality_label']})")
    assert 50 <= agg["virality_score"] <= 100, \
        "known-strong video should still score well despite tag data being unavailable"

    # --- suggestions shouldn't aggressively push "add these tags" in this case ---
    sugs = scorer.build_suggestions(h, md, block)
    tag_sugs = [s for s in sugs if s["area"] == "tags"]
    for s in tag_sugs:
        assert s["priority"] != "high", \
            f"tag suggestion should not be high-priority when tags are unavailable: {s}"
    print(f"Suggestion list: {len(sugs)} items; tag suggestions are advisory, not corrective.")

    # --- VideoNotFoundError when no items returned; must NOT fall back to yt-dlp ---
    empty_response = {"items": [], "pageInfo": {"totalResults": 0}}
    def empty_urlopen(req, timeout=None):  # noqa: ARG001
        return FakeResponse(empty_response)
    with mock.patch.dict(os.environ, {"YOUTUBE_API_KEY": "TEST_KEY"}, clear=False), \
         mock.patch.object(youtube, "urlopen", side_effect=empty_urlopen):
        try:
            youtube.fetch_metadata("dQw4w9WgXcQ")
            raise AssertionError("expected VideoNotFoundError for empty items[]")
        except youtube.VideoNotFoundError as e:
            assert "No video found" in str(e)
            print(f"Empty items[] raises VideoNotFoundError (no yt-dlp fallback): {e}")

    print("\nAll Data API pipeline assertions passed ✓")


if __name__ == "__main__":
    main()
