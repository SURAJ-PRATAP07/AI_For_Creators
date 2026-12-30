"""Preprocessing, anonymisation, and simulated pricing for Phase 1.

Converts raw collected YouTube post JSON (stored privately in `data/raw/`,
gitignored) into the clean, anonymised unified dataset schema specified in
`PROJECT_GUIDE.md`.

Important:
- Raw channel names, channel IDs, and URLs are stripped from all processed outputs.
- Simulated creator sponsorship fees are explicitly labelled `price_source = "SIMULATED"`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.config import (
    PRICE_LABEL_SIMULATED,
    RAW_CREATOR_MAP_FILE,
    SIMULATED_PRICING_CONFIG,
    UNIFIED_COLUMNS,
)

URL_RE = re.compile(r"https?://\S+|www\.\S+")


def parse_iso8601_duration_seconds(duration: str | None) -> int | None:
    """Parse YouTube ISO-8601 duration strings (e.g. 'PT1M12S', 'PT45S') to seconds."""
    if not duration or not isinstance(duration, str):
        return None
    match = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", duration.strip())
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def infer_content_format(duration_seconds: int | None, title: str, description: str) -> str:
    """Classify YouTube uploads into 'short' or 'video' using duration and hashtags."""
    combined = f"{title} {description}".lower()
    if "#shorts" in combined or "#short" in combined:
        return "short"
    if duration_seconds is not None and duration_seconds <= 65:
        return "short"
    return "video"


def _scrub_channel_references(text: str, raw_name: str | None) -> str:
    """Remove direct URLs and obvious mentions of the creator's raw channel name."""
    cleaned = URL_RE.sub("", text or "")
    if raw_name and len(raw_name.strip()) >= 3:
        pattern = re.compile(re.escape(raw_name.strip()), re.IGNORECASE)
        cleaned = pattern.sub("[CREATOR]", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_unified_dataset(
    raw_json_path: Path,
    creator_map_output: Path = RAW_CREATOR_MAP_FILE,
    min_posts_per_creator: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Transform raw YouTube API output into an anonymised unified DataFrame.

    Args:
        raw_json_path: Path to raw collected JSON written by `phase1_collect_data.py`.
        creator_map_output: Private gitignored path for raw-to-anonymised ID mapping.
        min_posts_per_creator: Optional floor to drop single-post channels.

    Returns:
        Tuple of `(unified_df, cleaning_report)`.
    """
    if not raw_json_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_json_path}. "
            "Run `python scripts/phase1_collect_data.py` first."
        )

    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    raw_posts: list[dict[str, Any]] = payload.get("posts", [])
    if not raw_posts:
        raise ValueError(f"No posts found in raw file: {raw_json_path}")

    # Build deterministic anonymised creator mapping sorted by raw_channel_id.
    unique_raw_ids = sorted({str(p["raw_channel_id"]) for p in raw_posts if p.get("raw_channel_id")})
    raw_to_anon = {raw_id: f"CR_{idx:03d}" for idx, raw_id in enumerate(unique_raw_ids, start=1)}

    # Persist private mapping only under gitignored data/raw/ for internal auditability.
    creator_map_output.parent.mkdir(parents=True, exist_ok=True)
    creator_map_output.write_text(
        json.dumps(
            {
                "note": "PRIVATE GITIGNORED MAP — do not share or commit to GitHub.",
                "raw_to_anonymised": raw_to_anon,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dropped_missing_date = 0
    dropped_missing_views = 0
    dropped_negative = 0
    records: list[dict[str, Any]] = []

    for post in raw_posts:
        raw_channel_id = str(post.get("raw_channel_id", "")).strip()
        if not raw_channel_id or raw_channel_id not in raw_to_anon:
            continue

        post_date = pd.to_datetime(post.get("published_at"), utc=True, errors="coerce")
        if pd.isna(post_date):
            dropped_missing_date += 1
            continue

        views_raw = post.get("views")
        if views_raw is None:
            dropped_missing_views += 1
            continue

        views = float(views_raw)
        likes = float(post.get("likes") or 0)
        comments = float(post.get("comments") or 0)
        followers = float(post["subscriber_count"]) if post.get("subscriber_count") is not None else np.nan

        if views < 0 or likes < 0 or comments < 0 or (not np.isnan(followers) and followers < 0):
            dropped_negative += 1
            continue

        title = str(post.get("title") or "")
        description = str(post.get("description") or "")
        duration_sec = parse_iso8601_duration_seconds(post.get("duration"))
        content_format = infer_content_format(duration_sec, title, description)

        raw_channel_title = str(post.get("raw_channel_title") or "")
        caption = _scrub_channel_references(f"{title}. {description[:400]}", raw_channel_title)

        engagement_rate = (likes + comments) / max(views, 1.0)

        records.append(
            {
                "creator_id": raw_to_anon[raw_channel_id],
                "platform": "youtube",
                "post_id": str(post["video_id"]),
                "post_date": post_date,
                "follower_count": followers,
                "content_category": str(post.get("content_category") or "general").strip().lower(),
                "content_format": content_format,
                "caption": caption,
                "views": views,
                "likes": likes,
                "comments": comments,
                "shares": np.nan,  # Public YouTube Data API v3 does not expose share counts.
                "engagement_rate": float(engagement_rate),
            }
        )

    df = pd.DataFrame(records, columns=UNIFIED_COLUMNS)

    # Deduplicate by (platform, post_id), keeping first chronological occurrence.
    before_dedup = len(df)
    df = df.sort_values(["post_date", "creator_id", "post_id"]).drop_duplicates(
        subset=["platform", "post_id"], keep="first"
    )
    dropped_duplicates = before_dedup - len(df)

    # Enforce optional minimum post count per creator.
    dropped_sparse_creators = 0
    if min_posts_per_creator > 1:
        counts = df["creator_id"].value_counts()
        keep_ids = counts[counts >= min_posts_per_creator].index
        dropped_sparse_creators = int((counts < min_posts_per_creator).sum())
        df = df[df["creator_id"].isin(keep_ids)].copy()

    df = df.sort_values(["post_date", "creator_id", "post_id"]).reset_index(drop=True)
    from utils.privacy import public_safe

    df = public_safe(df, collected_at=payload.get("collected_at_utc"))

    cleaning_report = {
        "raw_post_count": len(raw_posts),
        "raw_creator_count": len(unique_raw_ids),
        "dropped_missing_date": dropped_missing_date,
        "dropped_missing_views": dropped_missing_views,
        "dropped_negative_metrics": dropped_negative,
        "dropped_duplicates": dropped_duplicates,
        "dropped_sparse_creators": dropped_sparse_creators,
        "clean_post_count": int(len(df)),
        "clean_creator_count": int(df["creator_id"].nunique()),
        "notes": [
            "YouTube Data API v3 does not expose public share counts (`shares` is null).",
            "`follower_count` reflects channel subscriber count snapshot at collection time — "
            "documented limitation (not historical pre-post subscriber time series).",
            "Creator names and raw channel IDs were anonymised to CR_001..CR_NNN.",
        ],
    }

    return df, cleaning_report


def generate_simulated_creator_prices(
    unified_df: pd.DataFrame,
    cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create a clearly labelled SIMULATED INR sponsorship price table per creator.

    Formula:
        raw_fee = base_fee_inr
                  + cpv_rate_inr * median_views
                  + follower_fee_per_1k_inr * (follower_count / 1000)
        estimated_price_inr = round_to_nearest(clip(raw_fee, min_fee, max_fee), round_to_inr)

    If `cutoff_date` is supplied (e.g., for backtesting), median views are computed
    strictly from posts prior to `cutoff_date` to avoid temporal leakage.
    """
    cfg = SIMULATED_PRICING_CONFIG
    source_df = unified_df.copy()
    if cutoff_date is not None:
        cutoff = pd.to_datetime(cutoff_date, utc=True)
        prior = source_df[pd.to_datetime(source_df["post_date"], utc=True) < cutoff]
        if not prior.empty:
            source_df = prior

    rows: list[dict[str, Any]] = []
    for creator_id, grp in source_df.groupby("creator_id", sort=True):
        median_views = float(grp["views"].median())
        followers = float(grp["follower_count"].median()) if grp["follower_count"].notna().any() else 0.0
        primary_category = str(grp["content_category"].mode().iloc[0])

        raw_fee = (
            cfg["base_fee_inr"]
            + cfg["cpv_rate_inr"] * median_views
            + cfg["follower_fee_per_1k_inr"] * (followers / 1000.0)
        )
        clipped = float(np.clip(raw_fee, cfg["min_fee_inr"], cfg["max_fee_inr"]))
        step = cfg["round_to_inr"]
        rounded = int(round(clipped / step) * step)

        rows.append(
            {
                "creator_id": creator_id,
                "primary_category": primary_category,
                "follower_count_snapshot": int(round(followers)),
                "historical_median_views": round(median_views, 1),
                "estimated_price_inr": rounded,
                "price_source": PRICE_LABEL_SIMULATED,
                "pricing_basis": (
                    f"SIMULATED: ₹{cfg['base_fee_inr']:,} base + "
                    f"₹{cfg['cpv_rate_inr']}/median_view + "
                    f"₹{cfg['follower_fee_per_1k_inr']}/1k_subs "
                    f"(clipped ₹{cfg['min_fee_inr']:,}–₹{cfg['max_fee_inr']:,})"
                ),
            }
        )

    return pd.DataFrame(rows)
