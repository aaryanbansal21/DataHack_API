"""Heuristic virality scorer.

Compares a video's metadata against category benchmarks derived from the 2026 trending dataset
and produces a set of 0–100 sub-scores, textual insights, and actionable suggestions.

The six heuristic sub-scores are:
  - title_quality          (length, patterns, trending-token overlap)
  - tag_relevance          (overlap with top trending tags for the category)
  - engagement_health      (like_rate / comment_rate vs category percentiles)
  - audience_traction      (raw views vs category percentiles — "has it actually moved?")
  - timing                 (publish hour vs category trending-hour distribution)
  - description_quality    (length, hashtags, links — a weak-but-useful signal)

Each sub-score has an ``evidence`` list explaining how we got there, so the frontend
can surface "why" alongside the number.

Gemini supplies three additional sub-scores (hook_strength, pacing, content_quality)
which are combined with these heuristics in ``aggregate.py``.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any

WORD_RE = re.compile(r"[A-Za-z0-9]+")
URL_RE = re.compile(r"https?://\S+")


def _has_emoji(s: str) -> bool:
    for ch in s:
        if ord(ch) < 128:
            continue
        if unicodedata.category(ch).startswith("S"):
            return True
    return False


def _percentile_rank(value: float | None, p25: float | None, p50: float | None,
                     p75: float | None, p90: float | None) -> float | None:
    """Return the approximate percentile (0–100) of ``value`` given four quantile anchors."""
    if value is None or any(x is None for x in (p25, p50, p75, p90)):
        return None
    if value <= p25:
        # scale 0..25 relative to 0..p25
        return max(0.0, (value / p25) * 25.0) if p25 > 0 else 0.0
    if value <= p50:
        return 25 + (value - p25) / max(p50 - p25, 1e-9) * 25
    if value <= p75:
        return 50 + (value - p50) / max(p75 - p50, 1e-9) * 25
    if value <= p90:
        return 75 + (value - p75) / max(p90 - p75, 1e-9) * 15
    # above p90 — asymptotic cap, so extreme outliers don't claim 100
    over = (value - p90) / max(p90, 1e-9)
    return min(99.0, 90 + math.tanh(over) * 9)


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


# --- sub-scorers ------------------------------------------------------------

def score_title(title: str, block: dict, tag_hits_hint: set[str] | None = None) -> dict:
    title = title or ""
    evidence: list[str] = []

    # Length — reward sitting between p25 and p75 of trending titles.
    p25 = block["title_char_len"]["p25"] or 0
    p50 = block["title_char_len"]["p50"] or 0
    p75 = block["title_char_len"]["p75"] or 0
    p90 = block["title_char_len"]["p90"] or 0
    n = len(title)
    if p50 and p25 <= n <= p75:
        len_score = 85 + (1 - abs(n - p50) / max(p75 - p25, 1)) * 15
        evidence.append(f"Title length {n} sits inside the trending sweet spot ({int(p25)}–{int(p75)} chars).")
    elif p90 and n > p90:
        len_score = 45
        evidence.append(f"Title length {n} is longer than 90% of trending videos in this category (p90={int(p90)}).")
    elif p25 and n < p25:
        len_score = 50
        evidence.append(f"Title is short ({n} chars) — trending titles in this category average {int(p50)} chars.")
    else:
        len_score = 70
        evidence.append(f"Title length {n} is acceptable (category median {int(p50)} chars).")

    # Pattern matching — reward using patterns that are common among trending titles.
    pattern_freq = block["title_pattern_freq"]
    pattern_score = 50.0
    has_q = "?" in title
    has_excl = "!" in title
    has_digit = any(c.isdigit() for c in title)
    has_em = _has_emoji(title)
    has_bracket = any(c in title for c in "|[]()")
    # Only "reward" when the pattern is notably common (>20% of trending titles).
    for flag, key, label in [
        (has_digit, "has_digit", "includes a number"),
        (has_em, "has_emoji", "uses an emoji"),
        (has_bracket, "has_pipe_or_bracket", "uses | or brackets"),
        (has_q, "has_question", "is framed as a question"),
        (has_excl, "has_exclamation", "uses an exclamation mark"),
    ]:
        freq = pattern_freq.get(key, 0) or 0
        if flag and freq > 0.2:
            pattern_score += (freq - 0.2) * 60
            evidence.append(f"Title {label} — common in {int(freq*100)}% of trending titles here.")
        elif (not flag) and freq > 0.5:
            pattern_score -= (freq - 0.5) * 40
            evidence.append(f"Over half of trending titles in this category {label}; yours doesn't.")

    # All-caps shouting penalty
    caps_words = sum(1 for w in title.split() if len(w) >= 3 and w.isupper())
    avg_caps = pattern_freq.get("avg_allcaps_words", 0) or 0
    if caps_words > avg_caps + 3:
        pattern_score -= 15
        evidence.append(f"{caps_words} ALL-CAPS words — more than typical; may read as spammy.")

    # Trending-token overlap
    tokens = {w.lower() for w in WORD_RE.findall(title) if len(w) > 2}
    trending_tokens = {t["token"] for t in block.get("top_title_tokens", [])}
    shared = tokens & trending_tokens
    if trending_tokens:
        token_score = min(100, 40 + len(shared) * 8)
        if shared:
            evidence.append(
                "Title reuses trending vocabulary: " + ", ".join(sorted(shared)[:6]) + "."
            )
        else:
            evidence.append("Title uses no tokens that appear in the top-trending title vocabulary for this category.")
    else:
        token_score = 60

    final = _clip(0.4 * len_score + 0.35 * _clip(pattern_score) + 0.25 * token_score)
    return {
        "score": round(final, 1),
        "sub": {
            "length": round(_clip(len_score), 1),
            "patterns": round(_clip(pattern_score), 1),
            "trending_token_overlap": round(token_score, 1),
        },
        "evidence": evidence,
    }


def score_tags(tags: list[str] | None, block: dict) -> dict:
    evidence: list[str] = []
    top_tags = [t["tag"] for t in block.get("top_tags", [])]
    top_set = set(top_tags)

    # `tags is None` ⇢ the metadata backend couldn't tell us (YouTube Data API only returns
    # tags to the channel owner). Treat as "unknown" and return a neutral score so we don't
    # penalise every video fetched via the public API.
    if tags is None:
        evidence.append(
            "Tag data isn't available via YouTube's public API for this video. "
            "Skipping tag score; compare your tags against the top trending tags below."
        )
        return {"score": 60.0, "sub": {"count": None, "overlap": None, "unavailable": True},
                "evidence": evidence, "missing_top_tags": top_tags[:10]}

    tags_lc = {t.lower().strip() for t in tags if t and t.strip()}
    if not tags_lc:
        evidence.append("No tags set. Trending videos in this category average several tags.")
        return {"score": 25.0, "sub": {"count": 0, "overlap": 0}, "evidence": evidence,
                "missing_top_tags": top_tags[:10]}

    overlap = sorted(tags_lc & top_set)
    # Count score: 3–15 tags is the usable band. Under-tagged is penalized more than over-tagged.
    n = len(tags_lc)
    if n < 3:
        count_score = 30 + n * 10
    elif n <= 15:
        count_score = 80
    else:
        count_score = max(40, 80 - (n - 15) * 2)

    overlap_score = min(100, 30 + len(overlap) * 12)
    if overlap:
        evidence.append(f"{len(overlap)} of your tags match the top trending tags for this category: "
                        + ", ".join(overlap[:6]) + ".")
    else:
        evidence.append("None of your tags match the top trending tags for this category.")

    # Suggest the 10 most-frequent tags you're missing (top 10 from the benchmark)
    missing = [t for t in top_tags if t not in tags_lc][:10]
    final = _clip(0.4 * count_score + 0.6 * overlap_score)
    return {
        "score": round(final, 1),
        "sub": {"count": round(count_score, 1), "overlap": round(overlap_score, 1), "num_tags": n,
                "num_overlap": len(overlap)},
        "evidence": evidence,
        "missing_top_tags": missing,
    }


def score_engagement(views: int, likes: int | None, comments: int | None, block: dict) -> dict:
    evidence: list[str] = []
    if not views or views <= 0:
        return {"score": 40.0, "sub": {}, "evidence": ["Video has no view count yet — can't score engagement."]}

    like_rate = (likes / views) if likes else None
    comment_rate = (comments / views) if comments else None

    lr = block["like_rate"]
    cr = block["comment_rate"]

    like_pct = _percentile_rank(like_rate, lr["p25"], lr["p50"], lr["p75"], lr["p90"])
    comment_pct = _percentile_rank(comment_rate, cr["p25"], cr["p50"], cr["p75"], cr["p90"])

    like_score = like_pct if like_pct is not None else 50.0
    comment_score = comment_pct if comment_pct is not None else 50.0

    if like_rate is not None:
        evidence.append(
            f"Like rate {like_rate*100:.2f}% — category median {lr['p50']*100:.2f}%, p90 {lr['p90']*100:.2f}%."
        )
    else:
        evidence.append("Like count unavailable (creator may have disabled it).")

    if comment_rate is not None:
        evidence.append(
            f"Comment rate {comment_rate*100:.3f}% — category median {cr['p50']*100:.3f}%, p90 {cr['p90']*100:.3f}%."
        )
    else:
        evidence.append("Comment count unavailable (may be disabled).")

    final = _clip(0.55 * like_score + 0.45 * comment_score)
    return {
        "score": round(final, 1),
        "sub": {
            "like_rate_percentile": round(like_score, 1),
            "comment_rate_percentile": round(comment_score, 1),
            "like_rate": like_rate,
            "comment_rate": comment_rate,
        },
        "evidence": evidence,
    }


def score_traction(views: int, block: dict) -> dict:
    evidence: list[str] = []
    pct = _percentile_rank(views, block["views"]["p25"], block["views"]["p50"],
                           block["views"]["p75"], block["views"]["p90"])
    if pct is None:
        return {"score": 40.0, "sub": {}, "evidence": ["No view data available."]}
    evidence.append(
        f"{views:,} views — category median is {int(block['views']['p50']):,}, "
        f"p90 {int(block['views']['p90']):,}."
    )
    return {"score": round(pct, 1), "sub": {"views_percentile": round(pct, 1)}, "evidence": evidence}


def score_timing(publish_time_iso: str | None, block: dict) -> dict:
    evidence: list[str] = []
    if not publish_time_iso:
        return {"score": 50.0, "sub": {}, "evidence": ["Publish time unknown — timing score is a neutral 50."]}
    try:
        ts = datetime.fromisoformat(publish_time_iso.replace("Z", "+00:00"))
    except ValueError:
        return {"score": 50.0, "sub": {}, "evidence": ["Publish timestamp could not be parsed."]}
    hour = ts.astimezone(timezone.utc).hour
    dist = block.get("publish_hour_utc_distribution", {})
    total = sum(int(v) for v in dist.values()) or 1
    counts = {int(k): int(v) for k, v in dist.items()}
    share = counts.get(hour, 0) / total
    peak_hour, peak_count = max(counts.items(), key=lambda x: x[1]) if counts else (12, 1)
    peak_share = peak_count / total

    # Normalize relative to peak share so the best hours get ~100.
    score = _clip((share / peak_share) * 100) if peak_share else 50.0
    evidence.append(
        f"Published at {hour:02d}:00 UTC — that hour produces {share*100:.1f}% of trending uploads "
        f"in this category (peak is {peak_hour:02d}:00 UTC at {peak_share*100:.1f}%)."
    )
    return {"score": round(score, 1), "sub": {"publish_hour_utc": hour, "share_of_trending": share,
                                                 "peak_hour_utc": peak_hour, "peak_share": peak_share},
            "evidence": evidence}


def score_description(description: str, block: dict) -> dict:
    description = description or ""
    evidence: list[str] = []
    n = len(description)
    urls = len(URL_RE.findall(description))
    hashtags = len(re.findall(r"#\w+", description))

    # Rough heuristic (not dataset-driven because description stats vary wildly across categories):
    # 150–1500 chars tends to feel intentional without being spammy; >3 URLs starts to feel like a dump.
    if n < 50:
        length_score = 35
        evidence.append("Description is very short — consider adding context, links, and a call-to-action.")
    elif n < 150:
        length_score = 55
        evidence.append("Description is brief. Add 2–3 more lines of context for the algorithm.")
    elif n <= 1500:
        length_score = 85
        evidence.append(f"Description length ({n} chars) is in the productive band (150–1500).")
    elif n <= 3000:
        length_score = 70
        evidence.append("Description is long but still readable.")
    else:
        length_score = 55
        evidence.append("Description is very long — most viewers never expand this far.")

    hashtag_score = 70
    if hashtags == 0:
        hashtag_score = 55
        evidence.append("No hashtags in description. 2–4 relevant hashtags can help discovery.")
    elif hashtags <= 5:
        hashtag_score = 90
        evidence.append(f"{hashtags} hashtags — in the helpful range.")
    else:
        hashtag_score = 55
        evidence.append(f"{hashtags} hashtags — trim to ≤5 to avoid looking spammy.")

    final = _clip(0.6 * length_score + 0.4 * hashtag_score)
    return {"score": round(final, 1),
            "sub": {"length": n, "urls": urls, "hashtags": hashtags},
            "evidence": evidence}


# --- Orchestration ----------------------------------------------------------

def score_all(metadata: dict, block: dict) -> dict:
    raw_tags = metadata.get("tags")  # list | None — preserve None to mean "unavailable"
    tag_hits = set(t.lower() for t in (raw_tags or []))
    title = score_title(metadata.get("title", ""), block, tag_hits)
    tags = score_tags(raw_tags, block)
    engagement = score_engagement(int(metadata.get("views") or 0),
                                   metadata.get("likes"),
                                   metadata.get("comments"),
                                   block)
    traction = score_traction(int(metadata.get("views") or 0), block)
    timing = score_timing(metadata.get("publish_time"), block)
    description = score_description(metadata.get("description", ""), block)

    return {
        "title_quality": title,
        "tag_relevance": tags,
        "engagement_health": engagement,
        "audience_traction": traction,
        "timing": timing,
        "description_quality": description,
    }


def build_suggestions(heuristic: dict, metadata: dict, block: dict) -> list[dict]:
    """Turn the weakest heuristic sub-scores into concrete, actionable suggestions."""
    suggestions: list[dict] = []

    # Title suggestions
    if heuristic["title_quality"]["score"] < 65:
        tokens_hint = [t["token"] for t in block.get("top_title_tokens", [])[:10]
                       if t["token"] not in (metadata.get("title", "").lower())]
        suggestions.append({
            "area": "title",
            "priority": "high",
            "suggestion": "Rework your title to mirror trending patterns in your category.",
            "examples": tokens_hint[:6],
        })

    # Tag suggestions — skip when tag data was unavailable (score would be the neutral 60).
    missing = heuristic["tag_relevance"].get("missing_top_tags", [])
    tag_unavailable = heuristic["tag_relevance"]["sub"].get("unavailable", False)
    if not tag_unavailable and heuristic["tag_relevance"]["score"] < 70 and missing:
        suggestions.append({
            "area": "tags",
            "priority": "high",
            "suggestion": f"Add these trending tags that fit your video: {', '.join(missing[:6])}",
            "examples": missing[:10],
        })
    elif tag_unavailable and missing:
        # Still surface the reference tags, but as "consider adding" guidance rather than fix-this.
        suggestions.append({
            "area": "tags",
            "priority": "low",
            "suggestion": (
                "YouTube hides your tags from the public API, so we can't audit them directly. "
                f"For reference, the most common trending tags in this category are: "
                f"{', '.join(missing[:6])}."
            ),
            "examples": missing[:10],
        })

    # Timing
    if heuristic["timing"]["score"] < 55:
        peak_hour = heuristic["timing"]["sub"].get("peak_hour_utc")
        if peak_hour is not None:
            suggestions.append({
                "area": "timing",
                "priority": "medium",
                "suggestion": f"Schedule uploads closer to {int(peak_hour):02d}:00 UTC — that's the peak upload hour for trending videos in this category.",
                "examples": [],
            })

    # Engagement
    if heuristic["engagement_health"]["score"] < 55 and (metadata.get("views") or 0) > 1000:
        suggestions.append({
            "area": "engagement",
            "priority": "medium",
            "suggestion": "Like and comment rates are below category median. Add a pinned comment with a question, or drop a CTA at 30% of the way through the video to drive interaction.",
            "examples": [],
        })

    # Description
    if heuristic["description_quality"]["score"] < 65:
        suggestions.append({
            "area": "description",
            "priority": "low",
            "suggestion": "Expand the description: 150–1500 chars, 2–4 relevant hashtags, and 1–2 links (social or related video).",
            "examples": [],
        })

    return suggestions
