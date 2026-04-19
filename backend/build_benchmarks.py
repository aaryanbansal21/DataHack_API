"""Build category-level benchmarks from the 2026 YouTube trending dataset.

Output: backend/data/benchmarks.json

For each YouTube category (plus a "global" bucket):
  - views, likes, comments, dislikes: p25, p50, p75, p90
  - like_rate, comment_rate, dislike_rate percentiles
  - title char-length and word-count distribution
  - title pattern frequency (question mark, exclamation, digits, emojis, all-caps words)
  - publish -> trending velocity (hours) percentiles
  - best publish hour (UTC) distribution among trending videos
  - top tags (frequency)
  - most common title tokens

Reads all *_Trending.csv files sitting next to this script's parent folder.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# --- Config -----------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent   # folder with the *_Trending.csv files
OUT_PATH = Path(__file__).resolve().parent / "data" / "benchmarks.json"

# Standard YouTube category id -> human name (public YouTube taxonomy)
CATEGORY_NAMES = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    18: "Short Movies",
    19: "Travel & Events",
    20: "Gaming",
    21: "Videoblogging",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
    30: "Movies",
    31: "Anime/Animation",
    32: "Action/Adventure",
    33: "Classics",
    34: "Comedy (shows)",
    35: "Documentary",
    36: "Drama",
    37: "Family",
    38: "Foreign",
    39: "Horror",
    40: "Sci-Fi/Fantasy",
    41: "Thriller",
    42: "Shorts",
    43: "Shows",
    44: "Trailers",
}

STOPWORDS = set("""a an the and or but if while is are was were be been being do does did
have has had of for to in on at with by from as it its this that these those i you he she we they
not no so up out over under about into your my our their his her about just like what when how why
who which ll ve re s t m d o amp vs via new official video full live hd""".split())

WORD_RE = re.compile(r"[A-Za-z0-9]+")
# Very rough emoji detector: any character whose unicode category starts with 'S' (symbol)
# AND is outside ASCII. Covers most emoji without requiring the `regex` package.
def _has_emoji(s: str) -> bool:
    for ch in s:
        if ord(ch) < 128:
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("S") or cat == "Cn":
            return True
        # many emoji are in Symbol, Other (So). Covered above.
    return False


def _parse_trending_date(token: str) -> datetime | None:
    """Dataset uses YY.DD.MM (e.g. '26.26.02' == 2026-02-26). Returns a UTC-naive datetime at 00:00."""
    if not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        yy, dd, mm = (int(p) for p in parts)
    except ValueError:
        return None
    year = 2000 + yy if yy < 70 else 1900 + yy
    try:
        return datetime(year, mm, dd, tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_publish(ts: str) -> datetime | None:
    if not isinstance(ts, str):
        return None
    try:
        # ISO 8601 with trailing Z
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _percentiles(series: pd.Series, qs=(0.25, 0.5, 0.75, 0.9)) -> dict:
    s = series.dropna()
    if s.empty:
        return {f"p{int(q*100)}": None for q in qs}
    return {f"p{int(q*100)}": float(s.quantile(q)) for q in qs}


def _title_features(title: str) -> dict:
    if not isinstance(title, str):
        title = ""
    words = title.split()
    has_digit = any(ch.isdigit() for ch in title)
    all_caps_words = sum(1 for w in words if len(w) >= 3 and w.isupper())
    return {
        "char_len": len(title),
        "word_count": len(words),
        "has_question": "?" in title,
        "has_exclamation": "!" in title,
        "has_digit": has_digit,
        "has_emoji": _has_emoji(title),
        "has_pipe_or_bracket": any(c in title for c in "|[]()"),
        "allcaps_word_count": all_caps_words,
    }


def _tokenize_title(title: str) -> list[str]:
    if not isinstance(title, str):
        return []
    return [w.lower() for w in WORD_RE.findall(title) if w.lower() not in STOPWORDS and len(w) > 2]


def _split_tags(raw: str) -> list[str]:
    if not isinstance(raw, str) or raw.strip().lower() in ("[none]", "none", ""):
        return []
    return [t.strip().lower() for t in raw.split("|") if t.strip()]


# --- Main -------------------------------------------------------------------

def load_all() -> pd.DataFrame:
    frames = []
    for f in sorted(DATA_DIR.glob("*_Trending.csv")):
        country = f.name.split("_")[0]
        df = pd.read_csv(f)
        df["country"] = country
        frames.append(df)
    if not frames:
        raise SystemExit(f"No *_Trending.csv found in {DATA_DIR}")
    return pd.concat(frames, ignore_index=True)


def compute_category_block(df: pd.DataFrame) -> dict:
    """Compute benchmarks for a single category (or the whole dataset)."""
    views = df["views"].astype("float")
    likes = df["likes"].astype("float")
    comments = df["comments"].astype("float")
    dislikes = df["dislikes"].astype("float")

    # Engagement rates (guard against divide-by-zero by masking zeros to NaN)
    safe_views = views.where(views > 0)
    like_rate = likes / safe_views
    comment_rate = comments / safe_views
    dislike_rate = dislikes / safe_views

    # Title features
    title_feats = df["title"].astype(str).apply(_title_features).apply(pd.Series)

    # Publish -> trending velocity in hours
    trend_dates = df["trending_date"].apply(_parse_trending_date)
    pub_dates = df["publish_time"].apply(_parse_publish)
    deltas = []
    publish_hours_utc = []
    for td, pd_ in zip(trend_dates, pub_dates):
        if td is not None and pd_ is not None:
            dt = (td - pd_).total_seconds() / 3600.0
            if dt >= 0:  # ignore impossible negatives from snapshot offsets
                deltas.append(dt)
        if pd_ is not None:
            publish_hours_utc.append(pd_.hour)
    velocity_series = pd.Series(deltas) if deltas else pd.Series(dtype=float)

    # Tag & title token frequency — keep top N
    tag_counter = Counter()
    for raw in df["tags"].dropna():
        tag_counter.update(_split_tags(raw))
    title_tok_counter = Counter()
    for t in df["title"].dropna():
        title_tok_counter.update(_tokenize_title(t))

    pub_hour_hist = Counter(publish_hours_utc)

    return {
        "video_count": int(len(df)),
        "views": _percentiles(views),
        "likes": _percentiles(likes),
        "comments": _percentiles(comments),
        "dislikes": _percentiles(dislikes),
        "like_rate": _percentiles(like_rate),
        "comment_rate": _percentiles(comment_rate),
        "dislike_rate": _percentiles(dislike_rate),
        "title_char_len": _percentiles(title_feats["char_len"]),
        "title_word_count": _percentiles(title_feats["word_count"]),
        "title_pattern_freq": {
            "has_question": float(title_feats["has_question"].mean()),
            "has_exclamation": float(title_feats["has_exclamation"].mean()),
            "has_digit": float(title_feats["has_digit"].mean()),
            "has_emoji": float(title_feats["has_emoji"].mean()),
            "has_pipe_or_bracket": float(title_feats["has_pipe_or_bracket"].mean()),
            "avg_allcaps_words": float(title_feats["allcaps_word_count"].mean()),
        },
        "publish_to_trend_hours": _percentiles(velocity_series),
        "publish_hour_utc_distribution": {str(h): int(pub_hour_hist.get(h, 0)) for h in range(24)},
        "top_tags": [{"tag": t, "count": c} for t, c in tag_counter.most_common(50)],
        "top_title_tokens": [{"token": t, "count": c} for t, c in title_tok_counter.most_common(50)],
    }


def main() -> None:
    print("Loading CSVs...", flush=True)
    df = load_all()
    print(f"Loaded {len(df):,} rows from {df['country'].nunique()} countries", flush=True)

    # Deduplicate (video_id, country) — same video re-trending across days would double-count.
    # Keep the snapshot with the highest views so the benchmarks reflect "peak trending" state.
    df = df.sort_values("views", ascending=False).drop_duplicates(subset=["video_id", "country"])
    print(f"After (video_id, country) dedup: {len(df):,} rows", flush=True)

    out: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_rows": int(len(df)),
        "countries": sorted(df["country"].unique().tolist()),
        "category_names": {str(k): v for k, v in CATEGORY_NAMES.items()},
        "global": compute_category_block(df),
        "by_category": {},
    }

    for cat_id, sub in df.groupby("category_id"):
        if len(sub) < 30:  # skip categories with too few samples to benchmark
            continue
        block = compute_category_block(sub)
        block["category_name"] = CATEGORY_NAMES.get(int(cat_id), f"Category {int(cat_id)}")
        out["by_category"][str(int(cat_id))] = block
        print(f"  cat {int(cat_id):2d} ({block['category_name']}): {len(sub)} rows", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    sys.exit(main())
