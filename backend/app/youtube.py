"""YouTube metadata fetcher using yt-dlp (no API key required).

Exposes:
  - parse_video_id(url_or_id) -> str | None
  - fetch_metadata(video_id_or_url) -> dict with fields shaped like the trending CSV
    plus a few extras (duration, thumbnail, channel subscriber estimate when available).
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

import yt_dlp

# Accepts: https://youtu.be/ID, https://www.youtube.com/watch?v=ID, /shorts/ID, /embed/ID,
# /live/ID, /v/ID, and bare 11-char IDs.
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def parse_video_id(value: str) -> str | None:
    if not value:
        return None
    value = value.strip()
    if _ID_RE.match(value):
        return value
    try:
        u = urlparse(value)
    except Exception:
        return None
    if not u.scheme and not u.netloc:
        # caller passed something weird that's not a URL and not an ID
        return None
    host = (u.netloc or "").lower()
    path = u.path or ""
    # youtu.be/<id>
    if host.endswith("youtu.be"):
        candidate = path.lstrip("/").split("/", 1)[0]
        return candidate if _ID_RE.match(candidate) else None
    # youtube.com variants
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(u.query or "")
        if "v" in qs and _ID_RE.match(qs["v"][0]):
            return qs["v"][0]
        for prefix in ("/shorts/", "/embed/", "/live/", "/v/"):
            if path.startswith(prefix):
                candidate = path[len(prefix):].split("/", 1)[0]
                if _ID_RE.match(candidate):
                    return candidate
    return None


_YTDLP_OPTS: dict[str, Any] = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "noplaylist": True,
    "extract_flat": False,
    # don't hit expensive endpoints we don't need
    "youtube_include_dash_manifest": False,
    "youtube_include_hls_manifest": False,
}


class MetadataError(RuntimeError):
    pass


def fetch_metadata(url_or_id: str) -> dict[str, Any]:
    """Pull public metadata for a YouTube video.

    Returns a dict with keys aligned to the training dataset where possible:
        video_id, title, description, channel_title, channel_id, tags (list[str]),
        category_id (int | None), category_name (str | None), views, likes,
        dislikes (None — YouTube removed this publicly), comments, publish_time (ISO 8601),
        duration_seconds, thumbnail_url, webpage_url, live_status, age_limit.
    """
    vid = parse_video_id(url_or_id) or url_or_id
    url = f"https://www.youtube.com/watch?v={vid}"

    try:
        with yt_dlp.YoutubeDL(_YTDLP_OPTS) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        raise MetadataError(f"Could not fetch YouTube metadata: {e}") from e

    # Map yt-dlp category string back to an integer id when we recognize it.
    raw_cat = (info.get("categories") or [None])[0]
    category_id, category_name = _match_category(raw_cat)

    upload_ts = info.get("timestamp")
    if upload_ts:
        publish_time = datetime.fromtimestamp(upload_ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    elif info.get("upload_date"):
        # Fallback: yt-dlp gives YYYYMMDD
        ud = info["upload_date"]
        publish_time = f"{ud[:4]}-{ud[4:6]}-{ud[6:8]}T00:00:00Z"
    else:
        publish_time = None

    tags = info.get("tags") or []
    if not tags and info.get("categories"):
        tags = []

    return {
        "video_id": info.get("id") or vid,
        "title": info.get("title") or "",
        "description": info.get("description") or "",
        "channel_title": info.get("channel") or info.get("uploader") or "",
        "channel_id": info.get("channel_id") or "",
        "channel_follower_count": info.get("channel_follower_count"),
        "tags": [str(t) for t in tags],
        "category_id": category_id,
        "category_name": category_name or raw_cat,
        "views": int(info.get("view_count") or 0),
        "likes": int(info.get("like_count") or 0) if info.get("like_count") is not None else None,
        "dislikes": None,  # YouTube removed the public dislike count in 2021
        "comments": int(info.get("comment_count") or 0) if info.get("comment_count") is not None else None,
        "publish_time": publish_time,
        "duration_seconds": int(info.get("duration") or 0),
        "thumbnail_url": info.get("thumbnail"),
        "webpage_url": info.get("webpage_url") or url,
        "live_status": info.get("live_status"),
        "age_limit": info.get("age_limit"),
    }


# yt-dlp returns the category as a string ("Entertainment", "Music", ...). We map those back to
# the numeric ids the training dataset uses so downstream heuristics can look up benchmarks.
_CATEGORY_STR_TO_ID = {
    "Film & Animation": 1,
    "Autos & Vehicles": 2,
    "Music": 10,
    "Pets & Animals": 15,
    "Sports": 17,
    "Short Movies": 18,
    "Travel & Events": 19,
    "Gaming": 20,
    "Videoblogging": 21,
    "People & Blogs": 22,
    "Comedy": 23,
    "Entertainment": 24,
    "News & Politics": 25,
    "Howto & Style": 26,
    "Education": 27,
    "Science & Technology": 28,
    "Nonprofits & Activism": 29,
}


def _match_category(raw: str | None) -> tuple[int | None, str | None]:
    if not raw:
        return None, None
    if raw in _CATEGORY_STR_TO_ID:
        return _CATEGORY_STR_TO_ID[raw], raw
    # Try a lenient match (case-insensitive, ignore ampersand variations)
    norm = raw.lower().replace(" and ", " & ").replace("&amp;", "&").strip()
    for key, cid in _CATEGORY_STR_TO_ID.items():
        if key.lower() == norm:
            return cid, key
    return None, raw
