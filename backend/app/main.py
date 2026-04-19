"""FastAPI entry point for the YouTube virality scorer.

Run locally:
    cd backend
    uvicorn app.main:app --reload --port 8000

Endpoints:
    GET  /              — service info
    GET  /health        — liveness probe + whether Gemini is configured
    POST /analyze       — main scoring endpoint (takes {url} or {video_id})
    GET  /benchmarks    — list of categories with video counts
    GET  /benchmarks/{category_id}
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load .env from either the project root or the backend/ folder, whichever exists.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _candidate in (os.path.join(_HERE, "..", "..", ".env"), os.path.join(_HERE, "..", ".env")):
    if os.path.exists(_candidate):
        load_dotenv(_candidate)

from . import aggregate, benchmarks, gemini, scorer, youtube

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
log = logging.getLogger("virality-api")

app = FastAPI(
    title="YouTube Virality Scorer API",
    description="Upload a YouTube URL, get a virality score + explanation grounded in the 2026 trending dataset.",
    version="0.1.0",
)

# CORS — wide open for the hackathon. Tighten for prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / response models --------------------------------------------

class AnalyzeRequest(BaseModel):
    url: str | None = Field(None, description="Full YouTube URL. Either `url` or `video_id` must be provided.")
    video_id: str | None = Field(None, description="11-char YouTube video ID.")
    use_gemini: bool | None = Field(
        None, description="Override Gemini usage. None = auto-detect from env. False = heuristics only."
    )


class AnalyzeResponse(BaseModel):
    video_id: str
    url: str
    metadata: dict[str, Any]
    category: dict[str, Any]
    virality_score: float
    virality_label: str
    used_gemini: bool
    sub_scores: dict[str, float]
    heuristic_breakdown: dict[str, Any]
    gemini_analysis: dict[str, Any] | None
    insights: list[str]
    suggestions: list[dict[str, Any]]
    benchmark_snapshot: dict[str, Any]


# --- Routes --------------------------------------------------------------

@app.get("/")
def root() -> dict:
    return {
        "service": "YouTube Virality Scorer",
        "version": "0.1.0",
        "gemini_configured": gemini.is_configured(),
        "endpoints": ["/health", "/analyze", "/benchmarks", "/benchmarks/{category_id}"],
    }


@app.get("/health")
def health() -> dict:
    try:
        data = benchmarks.load()
        ok = True
    except Exception as e:  # noqa: BLE001
        data = {"error": str(e)}
        ok = False
    return {
        "ok": ok,
        "gemini_configured": gemini.is_configured(),
        "benchmarks_rows": data.get("source_rows") if ok else None,
        "categories_available": list((data.get("by_category") or {}).keys()) if ok else [],
    }


@app.get("/benchmarks")
def list_benchmarks() -> dict:
    data = benchmarks.load()
    cats = []
    for cid, block in (data.get("by_category") or {}).items():
        cats.append({
            "category_id": int(cid),
            "category_name": block.get("category_name"),
            "video_count": block.get("video_count"),
            "median_views": (block.get("views") or {}).get("p50"),
        })
    return {
        "generated_at": data.get("generated_at"),
        "source_rows": data.get("source_rows"),
        "countries": data.get("countries"),
        "categories": sorted(cats, key=lambda x: -x["video_count"]),
    }


@app.get("/benchmarks/{category_id}")
def get_category(category_id: int) -> dict:
    block, label = benchmarks.for_category(category_id)
    out = dict(block)
    out["category_name"] = label
    out["category_id"] = category_id
    return out


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    if not req.url and not req.video_id:
        raise HTTPException(status_code=400, detail="Provide either `url` or `video_id`.")

    target = req.url or req.video_id or ""
    vid = youtube.parse_video_id(target) or req.video_id
    if not vid:
        raise HTTPException(status_code=400,
                            detail=f"Could not parse a YouTube video id from {target!r}.")

    canonical_url = f"https://www.youtube.com/watch?v={vid}"

    # 1) Metadata — blocking network call, run in thread so async loop stays free.
    try:
        metadata = await asyncio.to_thread(youtube.fetch_metadata, vid)
    except youtube.VideoNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except youtube.MetadataError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    # 2) Look up the category benchmarks
    block, label = benchmarks.for_category(metadata.get("category_id"))

    # 3) Heuristic scoring (pure CPU, instant)
    heuristic = scorer.score_all(metadata, block)

    # 4) Gemini analysis (async network call; run in thread). Skip if explicitly disabled.
    gemini_result: dict | None = None
    if req.use_gemini is not False and gemini.is_configured():
        try:
            gemini_result = await asyncio.to_thread(
                gemini.analyze_video, canonical_url, category_name=label
            )
        except Exception as e:  # noqa: BLE001
            log.warning("Gemini call raised: %s", e)
            gemini_result = None

    # 5) Aggregate to a final virality score
    agg = aggregate.aggregate(heuristic, gemini_result)

    # 6) Build flat insight list for the dashboard
    insights: list[str] = []
    for key in ("title_quality", "tag_relevance", "engagement_health",
                "audience_traction", "timing", "description_quality"):
        insights.extend(heuristic[key].get("evidence", []))
    if gemini_result:
        for key in ("hook_strength", "pacing", "content_quality", "retention_risk",
                    "thumbnail_fit", "topic_fit"):
            item = gemini_result.get(key) or {}
            if item.get("reason"):
                insights.append(f"[Gemini · {key.replace('_', ' ')}] {item['reason']}")
        if gemini_result.get("summary"):
            insights.insert(0, f"[Gemini summary] {gemini_result['summary']}")

    suggestions = scorer.build_suggestions(heuristic, metadata, block)
    if gemini_result:
        for idea in (gemini_result.get("suggested_improvements") or []):
            suggestions.append({"area": "content", "priority": "high",
                                 "suggestion": str(idea), "examples": [], "source": "gemini"})

    # 7) Trim benchmarks to only what the frontend needs to render comparison charts,
    # so the response stays <30 KB instead of shipping the full benchmarks blob.
    benchmark_snapshot = {
        "video_count": block.get("video_count"),
        "views_p50": (block.get("views") or {}).get("p50"),
        "views_p90": (block.get("views") or {}).get("p90"),
        "like_rate_p50": (block.get("like_rate") or {}).get("p50"),
        "like_rate_p90": (block.get("like_rate") or {}).get("p90"),
        "comment_rate_p50": (block.get("comment_rate") or {}).get("p50"),
        "comment_rate_p90": (block.get("comment_rate") or {}).get("p90"),
        "title_char_len_p50": (block.get("title_char_len") or {}).get("p50"),
        "top_tags": block.get("top_tags", [])[:15],
        "top_title_tokens": block.get("top_title_tokens", [])[:15],
    }

    return AnalyzeResponse(
        video_id=vid,
        url=canonical_url,
        metadata={
            "title": metadata.get("title"),
            "channel_title": metadata.get("channel_title"),
            "channel_id": metadata.get("channel_id"),
            "channel_follower_count": metadata.get("channel_follower_count"),
            "publish_time": metadata.get("publish_time"),
            "duration_seconds": metadata.get("duration_seconds"),
            "views": metadata.get("views"),
            "likes": metadata.get("likes"),
            "comments": metadata.get("comments"),
            "thumbnail_url": metadata.get("thumbnail_url"),
            "tags_count": len(metadata.get("tags") or []),
        },
        category={
            "id": metadata.get("category_id"),
            "name": label,
        },
        virality_score=agg["virality_score"],
        virality_label=agg["virality_label"],
        used_gemini=agg["used_gemini"],
        sub_scores=agg["sub_scores"],
        heuristic_breakdown=heuristic,
        gemini_analysis=gemini_result,
        insights=insights,
        suggestions=suggestions,
        benchmark_snapshot=benchmark_snapshot,
    )
