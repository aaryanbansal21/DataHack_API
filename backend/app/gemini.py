"""Gemini-powered video analysis.

Gemini 1.5/2.x can ingest a YouTube URL directly and reason over the video's transcript,
pacing, and visual hook without us having to download anything. We ask it to return
a strict JSON object so the API can surface structured sub-scores next to the heuristic ones.

Set GEMINI_API_KEY in .env (or the environment) to enable. If the key is missing or the call
fails, ``analyze_video`` returns ``None`` and the API falls back to heuristic-only scoring.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

log = logging.getLogger(__name__)

# Model must support YouTube URL ingestion. 2.5-flash is cheap and fast; if Gemini's schema
# rejects the fileData form later, fall back to 1.5-flash which was the original video-capable model.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


SYSTEM_PROMPT = """You are a YouTube virality analyst. You will watch the YouTube video at the given URL
and rate it against the habits of videos that went viral on the YouTube Trending page in 2026.

You MUST respond with ONLY a valid JSON object matching this schema — no prose, no markdown fences:
{
  "hook_strength": { "score": <0-100>, "reason": "<one sentence about the first 5-10 seconds>" },
  "pacing": { "score": <0-100>, "reason": "<one sentence on whether the edit keeps attention>" },
  "content_quality": { "score": <0-100>, "reason": "<one sentence on production value / clarity>" },
  "retention_risk": { "score": <0-100, 100 = lowest risk>, "reason": "<one sentence on where viewers might drop off>" },
  "thumbnail_fit": { "score": <0-100>, "reason": "<one sentence on whether the thumbnail matches the payoff>" },
  "topic_fit": { "score": <0-100>, "reason": "<one sentence on how well the topic matches what currently trends in this niche>" },
  "summary": "<2-3 sentence description of what the video actually is>",
  "top_strengths": ["<short phrase>", "<short phrase>", "<short phrase>"],
  "top_weaknesses": ["<short phrase>", "<short phrase>", "<short phrase>"],
  "suggested_improvements": ["<specific, actionable idea>", "<specific, actionable idea>", "<specific, actionable idea>"]
}

Be concise, specific, and critical. Do not flatter. If you cannot access the video, return
the JSON object with every score = null and a "summary" explaining why.
"""


def is_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def analyze_video(video_url: str, *, category_name: str | None = None,
                  timeout_s: float = 60.0) -> dict[str, Any] | None:
    """Ask Gemini to watch a YouTube URL and return structured virality signals.

    Returns ``None`` if the API key is not set, the SDK is missing, or the call fails.
    Callers should treat a ``None`` return as "Gemini unavailable — use heuristics only".
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        log.warning("google-genai not installed — skipping Gemini analysis")
        return None

    user_prompt = (
        f"Video URL: {video_url}\n"
        f"Known category from YouTube: {category_name or 'unknown'}\n\n"
        "Watch the video and return the JSON object defined in the system instructions. "
        "Score honestly. If the video is very short (<30s), still grade every dimension."
    )

    try:
        client = genai.Client(api_key=api_key)
        contents = [
            types.Content(role="user", parts=[
                types.Part(file_data=types.FileData(file_uri=video_url, mime_type="video/*")),
                types.Part(text=user_prompt),
            ])
        ]
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.3,
                max_output_tokens=1024,
            ),
        )
        text = (response.text or "").strip()
    except Exception as e:  # noqa: BLE001 — we want the heuristic path to keep working on any failure.
        log.warning("Gemini analysis failed: %s", e)
        return None

    return _parse_gemini_json(text)


def _parse_gemini_json(text: str) -> dict[str, Any] | None:
    """Gemini normally obeys response_mime_type=application/json, but if a model wraps the
    response in ```json ... ``` or adds a preamble we still want to recover."""
    if not text:
        return None
    # Strip common markdown fences
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    # Find the first { ... last } if the model added extra text
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        text = text[first:last + 1]
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        log.warning("Gemini returned unparseable JSON: %r", text[:200])
    return None


def gemini_composite_score(result: dict[str, Any]) -> float | None:
    """Combine Gemini's dimensional scores into a single 0-100 number.

    Weighting: hook and pacing dominate (viewers decide in the first 10 seconds, then in the
    middle third). Thumbnail + topic_fit matter but are partially redundant with heuristics.
    """
    weights = {
        "hook_strength": 0.30,
        "pacing": 0.20,
        "content_quality": 0.15,
        "retention_risk": 0.15,
        "thumbnail_fit": 0.10,
        "topic_fit": 0.10,
    }
    total_weight = 0.0
    weighted = 0.0
    for key, w in weights.items():
        item = result.get(key) if isinstance(result, dict) else None
        score = item.get("score") if isinstance(item, dict) else None
        if isinstance(score, (int, float)):
            weighted += score * w
            total_weight += w
    if total_weight <= 0:
        return None
    return round(weighted / total_weight, 1)
