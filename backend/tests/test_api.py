"""Integration test for the FastAPI app using TestClient and a stubbed YouTube fetcher.

We can't reach YouTube or Gemini from the sandbox, so we monkey-patch
``app.youtube.fetch_metadata`` with a mock before the request hits.

Run: python3 -m tests.test_api
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import main, youtube  # noqa: E402
from tests.test_pipeline import STRONG_VIDEO, WEAK_VIDEO  # noqa: E402


STRONG_ID = "STRONG1stID"   # 11-char, alnum → passes parse_video_id
WEAK_ID = "WEAK1videoI"     # 11-char, alnum


def stub_fetch_metadata(vid_or_url: str) -> dict:
    # ``main.analyze`` passes the parsed video_id through, so map the two mock ids.
    if WEAK_ID in vid_or_url:
        return dict(WEAK_VIDEO)
    return dict(STRONG_VIDEO)


def main_fn() -> None:
    # Patch the attribute the FastAPI handler actually calls.
    youtube.fetch_metadata = stub_fetch_metadata  # type: ignore[assignment]

    client = TestClient(main.app)

    # GET /
    r = client.get("/")
    assert r.status_code == 200, r.text
    root = r.json()
    print("GET / ->", {k: root[k] for k in ("service", "version", "gemini_configured")})

    # GET /health
    r = client.get("/health")
    assert r.status_code == 200, r.text
    health = r.json()
    print("GET /health ->", {"ok": health["ok"], "rows": health["benchmarks_rows"],
                              "categories": len(health["categories_available"])})

    # GET /benchmarks
    r = client.get("/benchmarks")
    assert r.status_code == 200, r.text
    bench = r.json()
    print(f"GET /benchmarks -> {len(bench['categories'])} cats, {bench['source_rows']} rows")

    # GET /benchmarks/{id}
    r = client.get("/benchmarks/24")
    assert r.status_code == 200, r.text
    cat = r.json()
    print(f"GET /benchmarks/24 -> {cat['category_name']} ({cat['video_count']} videos)")

    # POST /analyze with a real-looking URL, using the stub. Force Gemini OFF for determinism.
    payload = {"url": f"https://youtu.be/{STRONG_ID}", "use_gemini": False}
    r = client.post("/analyze", json=payload)
    if r.status_code != 200:
        print("POST /analyze failed:", r.status_code, r.text)
        raise SystemExit(1)
    resp = r.json()
    print("\nPOST /analyze (strong, heuristic-only) response summary:")
    print(f"  video_id={resp['video_id']}  category={resp['category']['name']}")
    print(f"  virality_score={resp['virality_score']} ({resp['virality_label']})")
    print("  sub_scores:")
    for k, v in resp["sub_scores"].items():
        print(f"    {k:24s} {v}")
    print(f"  {len(resp['insights'])} insights, {len(resp['suggestions'])} suggestions")

    # Weak video
    r = client.post("/analyze", json={"video_id": WEAK_ID, "use_gemini": False})
    # We pass a valid-looking 11-char id so the parser accepts it; the stub maps it to WEAK.
    assert r.status_code == 200, r.text
    weak = r.json()
    print(f"\nPOST /analyze (weak) -> score {weak['virality_score']} ({weak['virality_label']})")

    assert resp["virality_score"] > weak["virality_score"], "strong must outscore weak"

    # Bad request paths
    r = client.post("/analyze", json={})
    assert r.status_code == 400
    r = client.post("/analyze", json={"url": "not a url"})
    assert r.status_code == 400
    print("\nError-path checks OK (400 on missing url and on unparseable url)")

    # Save the full strong-video response for the frontend team
    out = Path(__file__).resolve().parents[1] / "sample_api_response.json"
    out.write_text(json.dumps(resp, indent=2, default=str))
    print(f"\nWrote sample API response ({out.stat().st_size/1024:.1f} KB) -> {out}")

    print("\nAll API integration assertions passed ✓")


if __name__ == "__main__":
    main_fn()
