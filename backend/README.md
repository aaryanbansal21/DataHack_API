# YouTube Virality Scorer — Backend API

A Python + FastAPI backend that takes a YouTube URL and returns a virality score (0–100)
plus a detailed, data-grounded explanation of **why** the video is or isn't likely to trend.

Scoring is **hybrid**:

- **Heuristics** compare the video's metadata against benchmarks computed from the 2026
  YouTube Trending dataset (178k rows across 11 countries, 14 categories). These produce six
  sub-scores: `title_quality`, `tag_relevance`, `engagement_health`, `audience_traction`,
  `timing`, `description_quality`.
- **Gemini** ingests the YouTube URL directly and grades the video itself — hook strength,
  pacing, production quality, retention risk, thumbnail fit, topic fit.

The final score is a weighted blend. If Gemini isn't configured or the call fails, the API
falls back cleanly to heuristic-only scoring.

---

## Quick start

```bash
cd backend

# 1. install deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. add your Gemini key to the project root .env (one level up from backend/)
#    GEMINI_API_KEY=...
#    GEMINI_MODEL=gemini-2.5-flash   # optional override

# 3. make sure the benchmarks JSON has been built (only needs to run once)
python build_benchmarks.py

# 4. start the API
uvicorn app.main:app --reload --port 8000
```

Then: `curl -s http://localhost:8000/health` and visit `http://localhost:8000/docs` for the
auto-generated Swagger UI.

---

## Endpoints

### `GET /`

Service info + whether Gemini is configured.

### `GET /health`

```json
{
  "ok": true,
  "gemini_configured": true,
  "benchmarks_rows": 178399,
  "categories_available": ["1","2","10","15","17","19","20","22","23","24","25","26","27","28"]
}
```

### `GET /benchmarks`

List of categories with their video counts and median views. Use this to render a
"what's my niche" picker on the frontend.

### `GET /benchmarks/{category_id}`

Full benchmark block for one category — percentile distributions for views/likes/comments,
title-length distribution, top tags, top title tokens, publish-hour distribution. Handy for
"how do I compare?" charts on the dashboard.

### `POST /analyze`  ⭐ main endpoint

**Request:**

```json
{
  "url": "https://www.youtube.com/watch?v=VIDEO_ID",
  "use_gemini": true
}
```

- Either `url` or `video_id` must be provided. `url` accepts `youtube.com/watch?v=...`,
  `youtu.be/...`, `youtube.com/shorts/...`, `youtube.com/embed/...`, or a bare 11-char id.
- `use_gemini` is optional. `null` (default) = auto-detect from env. `false` = skip Gemini.

**Response (200):**

```jsonc
{
  "video_id": "dQw4w9WgXcQ",
  "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",

  "metadata": {
    "title": "...",
    "channel_title": "...",
    "channel_id": "...",
    "channel_follower_count": 12345678,
    "publish_time": "2026-02-25T18:01:17+00:00",
    "duration_seconds": 135,
    "views": 3200000,
    "likes": 95000,
    "comments": 5800,
    "thumbnail_url": "https://i.ytimg.com/...",
    "tags_count": 9
  },

  "category": { "id": 24, "name": "Entertainment" },

  "virality_score": 79.8,          // 0–100
  "virality_label": "Likely",      // "Very unlikely" | "Unlikely" | "Moderate" | "Likely" | "Very likely"
  "used_gemini": true,

  "sub_scores": {
    "title_quality": 78.0,
    "tag_relevance": 78.8,
    "engagement_health": 62.7,
    "audience_traction": 94.5,
    "timing": 72.7,
    "description_quality": 87.0,
    "hook_strength": 82.0,         // only present when used_gemini=true
    "pacing": 75.0,
    "content_quality": 88.0,
    "retention_risk": 78.0,
    "thumbnail_fit": 85.0,
    "topic_fit": 90.0
  },

  "heuristic_breakdown": {
    "title_quality": {
      "score": 78.0,
      "sub": { "length": 95.0, "patterns": 70.1, "trending_token_overlap": 56.0 },
      "evidence": [
        "Title length 44 sits inside the trending sweet spot (39–76 chars).",
        "Title includes a number — common in 37% of trending titles here.",
        "..."
      ]
    },
    "tag_relevance": { "...": "..." },
    "engagement_health": { "...": "..." },
    "audience_traction": { "...": "..." },
    "timing": { "...": "..." },
    "description_quality": { "...": "..." }
  },

  "gemini_analysis": {             // null when Gemini is disabled or failed
    "hook_strength": { "score": 82, "reason": "Opens on a tight fight choreography shot." },
    "pacing": { "score": 75, "reason": "..." },
    "content_quality": { "score": 88, "reason": "..." },
    "retention_risk": { "score": 78, "reason": "..." },
    "thumbnail_fit": { "score": 85, "reason": "..." },
    "topic_fit": { "score": 90, "reason": "..." },
    "summary": "An official theatrical trailer...",
    "top_strengths": ["strong opening shot", "established IP", "clear release date callout"],
    "top_weaknesses": ["mid-trailer lull"],
    "suggested_improvements": [
      "Tighten the middle 20s by cutting the exposition shots.",
      "..."
    ]
  },

  "insights": [
    "Title length 44 sits inside the trending sweet spot (39–76 chars).",
    "Title reuses trending vocabulary: 2026, trailer.",
    "[Gemini summary] An official theatrical trailer for...",
    "[Gemini · hook strength] Opens on a tight fight choreography shot."
  ],

  "suggestions": [
    {
      "area": "tags",
      "priority": "high",
      "suggestion": "Add these trending tags that fit your video: music, shorts, ...",
      "examples": ["music", "shorts", "..."]
    }
  ],

  "benchmark_snapshot": {
    "video_count": 28999,
    "views_p50": 161395.0,
    "views_p90": 2057837.4,
    "like_rate_p50": 0.027,
    "like_rate_p90": 0.090,
    "comment_rate_p50": 0.0013,
    "comment_rate_p90": 0.0041,
    "title_char_len_p50": 54.0,
    "top_tags": [{ "tag": "trailer", "count": 3120 }, "..."],
    "top_title_tokens": [{ "token": "trailer", "count": 2800 }, "..."]
  }
}
```

**Errors:**

| Status | Meaning |
|-------:|---------|
| `400`  | Missing both `url` and `video_id`, or URL couldn't be parsed. |
| `502`  | yt-dlp couldn't reach YouTube / video is private / deleted. Response body has the reason. |
| `500`  | Unhandled — check server logs. |

A pre-generated example response lives at `backend/sample_api_response.json`.

---

## Frontend rendering guide

Each sub-score is `0-100`. Suggested UI:

- **Hero**: big gauge showing `virality_score` colored by `virality_label`
  (red → green from "Very unlikely" to "Very likely"). Badge `used_gemini` as "Deep analysis".
- **Sub-score grid**: six heuristic sub-scores in one column, six Gemini sub-scores in another
  (if present). Each card shows the score, the label, and the top `evidence` string from
  `heuristic_breakdown[key].evidence` or `gemini_analysis[key].reason`.
- **Benchmark comparison**: three small bar charts (views / like-rate / comment-rate) comparing
  the user's video against the `benchmark_snapshot.*_p50` and `*_p90` values.
- **Tag explorer**: `benchmark_snapshot.top_tags` — highlight which ones the user already
  uses vs. which are missing. The `suggestions[]` item with `area == "tags"` lists the top
  missing tags ready to copy.
- **Action list**: render `suggestions[]` sorted by `priority` (`high` → `low`). Each
  suggestion has an `area` chip (title / tags / engagement / timing / description / content).
- **Insight feed**: a scrollable list of `insights[]` strings — chronological, already
  written in UI-friendly prose.

---

## Project layout

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI app, routes, request/response models
│   ├── youtube.py        # yt-dlp metadata fetcher + URL parser
│   ├── benchmarks.py     # load/cached access to benchmarks.json
│   ├── scorer.py         # heuristic sub-scores + insight/suggestion builder
│   ├── gemini.py         # Gemini video ingestion
│   └── aggregate.py      # weighted sum → final virality_score
├── data/
│   └── benchmarks.json   # produced by build_benchmarks.py (~140 KB)
├── tests/
│   ├── test_pipeline.py  # offline: mock metadata → scorer → aggregator
│   └── test_api.py       # offline: FastAPI routes with stubbed fetcher
├── build_benchmarks.py   # one-time: raw CSVs → benchmarks.json
├── requirements.txt
├── sample_api_response.json
└── README.md
```

---

## Notes for future versions

- **YouTube Data API fallback.** `yt-dlp` is gratis but can break when YouTube changes their
  front-end. Adding an optional `YOUTUBE_API_KEY` code path (`googleapiclient.discovery`)
  would make the fetcher more robust for production.
- **Caching.** `/analyze` is expensive (Gemini + yt-dlp). Add Redis with a 15-minute TTL keyed
  on `video_id` so the dashboard can refresh without re-paying.
- **Tiny ML model.** A gradient boosting model trained on the full 178k rows would probably
  beat the heuristic + Gemini blend on pure score calibration — worth exploring post-hackathon.
- **More categories.** Categories with <30 training rows (Nonprofits, Shorts) currently fall
  back to the global block. Pulling more data or sharing benchmarks across sibling categories
  would close those gaps.
