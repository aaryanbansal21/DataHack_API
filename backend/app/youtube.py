"""YouTube metadata fetcher.

Two backends are supported and chosen at call-time:

1. **YouTube Data API v3** (preferred on cloud hosts).
   Activates when the ``YOUTUBE_API_KEY`` env var is set. Uses the official public API,
   which doesn't get rate-limited or bot-challenged the way scraping does. Free quota is
   10,000 units/day and each ``videos.list`` call costs 1 unit.

2. **yt-dlp** (fallback for local dev).
   Works without any API key but is blocked by YouTube on datacenter IPs
   (Render, Railway, Fly.io, etc. all get "Sign in to confirm you're not a bot"). Fine on
   a laptop, not on a deployed server.

Public functions:
    - ``parse_video_id(url_or_id) -> str | None``
    - ``fetch_metadata(url_or_id) -> dict``   (auto-selects backend)

Both backends return the same dict shape so the rest of the app doesn't need to care.
A ``tags`` value of ``None`` means "data unavailable"; ``[]`` means "creator set no tags".
The Data API only exposes tags to the owner of the video, so it returns ``None``.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

log = logging.getLogger(__name__)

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


class MetadataError(RuntimeError):
    """Raised when neither backend could fetch metadata for a video."""


class VideoNotFoundError(MetadataError):
    """Raised when the Data API authoritatively says the video doesn't exist /
    is private / deleted / region-locked. Do NOT fall back to yt-dlp for these —
    yt-dlp can't find what YouTube's own API can't."""


def fetch_metadata(url_or_id: str) -> dict[str, Any]:
    """Pull public metadata. Uses YouTube Data API if ``YOUTUBE_API_KEY`` is set, else yt-dlp.

    Returns a dict with keys: ``video_id, title, description, channel_title, channel_id,
    channel_follower_count, tags (list|None), category_id, category_name, views, likes,
    dislikes (always None — YouTube removed public dislikes in 2021), comments,
    publish_time (ISO 8601 Z), duration_seconds, thumbnail_url, webpage_url, live_status,
    age_limit, source`` (which backend was used).
    """
    vid = parse_video_id(url_or_id) or url_or_id
    api_key = os.getenv("YOUTUBE_API_KEY")

    # Cloud-safe path first
    if api_key:
        try:
            return _fetch_via_data_api(vid, api_key)
        except VideoNotFoundError:
            # Authoritative "doesn't exist" — propagate, do not fall back.
            raise
        except MetadataError as e:
            log.warning("YouTube Data API transient failure, falling back to yt-dlp: %s", e)

    # Local-dev / fallback path
    return _fetch_via_ytdlp(vid)


# ---------------------------------------------------------------------------
# YouTube Data API v3 backend
# ---------------------------------------------------------------------------

_DATA_API_URL = "https://www.googleapis.com/youtube/v3/videos"

# YouTube returns ISO 8601 durations like PT1H2M3S / PT42S / PT.
_DURATION_RE = re.compile(r"^P(?:\d+D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def _parse_iso8601_duration(s: str | None) -> int:
    if not s:
        return 0
    m = _DURATION_RE.match(s)
    if not m:
        return 0
    h, mi, se = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + int(se or 0)


def _fetch_via_data_api(vid: str, api_key: str, *, timeout_s: float = 15.0) -> dict[str, Any]:
    params = {
        "id": vid,
        "part": "snippet,statistics,contentDetails,status",
        "key": api_key,
    }
    url = f"{_DATA_API_URL}?{urlencode(params)}"
    req = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        raise MetadataError(
            f"YouTube Data API returned HTTP {e.code}: {body[:300]}"
        ) from e
    except URLError as e:
        raise MetadataError(f"Could not reach YouTube Data API: {e.reason}") from e

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise MetadataError(f"YouTube Data API returned invalid JSON: {e}") from e

    items = data.get("items") or []
    if not items:
        raise VideoNotFoundError(
            f"No video found for id {vid!r}. It may be private, deleted, region-locked, "
            f"or the id could be wrong."
        )

    item = items[0]
    snippet = item.get("snippet") or {}
    stats = item.get("statistics") or {}
    details = item.get("contentDetails") or {}

    # Tags: the Data API only returns snippet.tags when the caller owns the video.
    # For our public-read flow the field is almost always absent — signal this as None
    # so the scorer can treat it as "unknown" rather than penalising the creator.
    tags = snippet.get("tags")
    if tags is None:
        tag_value: list[str] | None = None
    else:
        tag_value = [str(t) for t in tags]

    # Thumbnail: prefer the biggest available.
    thumbs = snippet.get("thumbnails") or {}
    thumbnail_url = None
    for key in ("maxres", "standard", "high", "medium", "default"):
        if key in thumbs and thumbs[key].get("url"):
            thumbnail_url = thumbs[key]["url"]
            break

    category_id_raw = snippet.get("categoryId")
    try:
        category_id = int(category_id_raw) if category_id_raw is not None else None
    except (TypeError, ValueError):
        category_id = None
    category_name = _CATEGORY_ID_TO_STR.get(category_id) if category_id is not None else None

    def _int_or_none(v: Any) -> int | None:
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "video_id": item.get("id") or vid,
        "title": snippet.get("title") or "",
        "description": snippet.get("description") or "",
        "channel_title": snippet.get("channelTitle") or "",
        "channel_id": snippet.get("channelId") or "",
        "channel_follower_count": None,  # requires a separate channels.list call; skip for now
        "tags": tag_value,
        "category_id": category_id,
        "category_name": category_name,
        "views": _int_or_none(stats.get("viewCount")) or 0,
        "likes": _int_or_none(stats.get("likeCount")),
        "dislikes": None,
        "comments": _int_or_none(stats.get("commentCount")),
        "publish_time": snippet.get("publishedAt"),
        "duration_seconds": _parse_iso8601_duration(details.get("duration")),
        "thumbnail_url": thumbnail_url,
        "webpage_url": f"https://www.youtube.com/watch?v={vid}",
        "live_status": snippet.get("liveBroadcastContent"),
        "age_limit": None,
        "source": "youtube_data_api",
    }


# ---------------------------------------------------------------------------
# yt-dlp backend (local dev only)
# ---------------------------------------------------------------------------

_YTDLP_OPTS: dict[str, Any] = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "noplaylist": True,
    "extract_flat": False,
    "youtube_include_dash_manifest": False,
    "youtube_include_hls_manifest": False,
}


def _fetch_via_ytdlp(vid: str) -> dict[str, Any]:
    # Deferred import so the app starts even if yt-dlp isn't installed in the image.
    try:
        import yt_dlp
    except ImportError as e:
        raise MetadataError(
            "yt-dlp is not installed and YOUTUBE_API_KEY is not set. "
            "Set YOUTUBE_API_KEY for cloud deploys, or install yt-dlp for local use."
        ) from e

    url = f"https://www.youtube.com/watch?v={vid}"
    try:
        with yt_dlp.YoutubeDL(_YTDLP_OPTS) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        raise MetadataError(f"yt-dlp could not fetch metadata: {e}") from e

    raw_cat = (info.get("categories") or [None])[0]
    category_id, category_name = _match_category(raw_cat)

    upload_ts = info.get("timestamp")
    if upload_ts:
        publish_time = datetime.fromtimestamp(upload_ts, tz=timezone.utc).isoformat().replace(
            "+00:00", "Z"
        )
    elif info.get("upload_date"):
        ud = info["upload_date"]
        publish_time = f"{ud[:4]}-{ud[4:6]}-{ud[6:8]}T00:00:00Z"
    else:
        publish_time = None

    raw_tags = info.get("tags")
    if raw_tags is None:
        tag_value: list[str] | None = None
    else:
        tag_value = [str(t) for t in raw_tags]

    return {
        "video_id": info.get("id") or vid,
        "title": info.get("title") or "",
        "description": info.get("description") or "",
        "channel_title": info.get("channel") or info.get("uploader") or "",
        "channel_id": info.get("channel_id") or "",
        "channel_follower_count": info.get("channel_follower_count"),
        "tags": tag_value,
        "category_id": category_id,
        "category_name": category_name or raw_cat,
        "views": int(info.get("view_count") or 0),
        "likes": int(info.get("like_count") or 0) if info.get("like_count") is not None else None,
        "dislikes": None,
        "comments": int(info.get("comment_count") or 0) if info.get("comment_count") is not None else None,
        "publish_time": publish_time,
        "duration_seconds": int(info.get("duration") or 0),
        "thumbnail_url": info.get("thumbnail"),
        "webpage_url": info.get("webpage_url") or url,
        "live_status": info.get("live_status"),
        "age_limit": info.get("age_limit"),
        "source": "yt_dlp",
    }


# ---------------------------------------------------------------------------
# Category mapping (shared)
# ---------------------------------------------------------------------------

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
_CATEGORY_ID_TO_STR = {v: k for k, v in _CATEGORY_STR_TO_ID.items()}


def _match_category(raw: str | None) -> tuple[int | None, str | None]:
    if not raw:
        return None, None
    if raw in _CATEGORY_STR_TO_ID:
        return _CATEGORY_STR_TO_ID[raw], raw
    norm = raw.lower().replace(" and ", " & ").replace("&amp;", "&").strip()
    for key, cid in _CATEGORY_STR_TO_ID.items():
        if key.lower() == norm:
            return cid, key
    return None, raw
