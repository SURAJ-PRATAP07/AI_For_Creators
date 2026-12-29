"""PHASE 1 — Step 1: Collect real public creator post histories via YouTube Data API v3.

Quota-efficient collection design (free tier = 10,000 units/day):
- `search.list` (100 units) is called only once per category query to discover channels.
- `channels.list` (1 unit / 50 channels) fetches uploads playlist IDs + subscriber count.
- `playlistItems.list` (1 unit / 50 posts) fetches historical video IDs per channel.
- `videos.list` (1 unit / 50 videos) fetches exact view/like/comment counts and metadata.

Usage:
    python scripts/phase1_collect_data.py
    python scripts/phase1_collect_data.py --channels-per-category 8 --videos-per-channel 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

# Ensure project root is importable when executed directly by a teammate.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (  # noqa: E402
    RAW_YOUTUBE_FILE,
    YOUTUBE_DISCOVERY_QUERIES,
    ensure_project_dirs,
    get_youtube_api_key,
)

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"


class YouTubeCollector:
    """Lightweight, quota-tracking wrapper around YouTube Data API v3."""

    def __init__(self, api_key: str, timeout: int = 20) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()
        self.quota_used = 0

    def _get(self, endpoint: str, params: dict[str, Any], cost: int) -> dict[str, Any]:
        query = {**params, "key": self.api_key}
        resp = self.session.get(f"{YOUTUBE_API_BASE}/{endpoint}", params=query, timeout=self.timeout)
        self.quota_used += cost
        if resp.status_code != 200:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text
            raise RuntimeError(f"YouTube API error ({resp.status_code}) on {endpoint}: {err_msg}")
        return resp.json()

    def discover_channel_ids(self, query: str, max_channels: int = 8) -> list[str]:
        """Discover active creator channels for a category query (100 quota units)."""
        data = self._get(
            "search",
            {
                "part": "snippet",
                "type": "video",
                "q": query,
                "regionCode": "IN",
                "relevanceLanguage": "en",
                "maxResults": 50,
                "order": "relevance",
            },
            cost=100,
        )
        seen: list[str] = []
        for item in data.get("items", []):
            cid = item.get("snippet", {}).get("channelId")
            if cid and cid not in seen:
                seen.append(cid)
            if len(seen) >= max_channels:
                break
        return seen

    def fetch_channel_metadata(self, channel_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch fetch subscriber count and uploads playlist ID (1 unit per 50 channels)."""
        result: dict[str, dict[str, Any]] = {}
        for i in range(0, len(channel_ids), 50):
            batch = channel_ids[i : i + 50]
            data = self._get(
                "channels",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": 50,
                },
                cost=1,
            )
            for item in data.get("items", []):
                cid = item["id"]
                stats = item.get("statistics", {})
                uploads_id = (
                    item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
                )
                if not uploads_id:
                    continue
                # Skip channels with hidden subscriber counts for clean evaluation.
                if stats.get("hiddenSubscriberCount"):
                    continue
                result[cid] = {
                    "raw_channel_id": cid,
                    "raw_channel_title": item.get("snippet", {}).get("title", ""),
                    "subscriber_count": int(stats["subscriberCount"])
                    if "subscriberCount" in stats
                    else None,
                    "uploads_playlist_id": uploads_id,
                }
        return result

    def fetch_recent_video_ids(self, playlist_id: str, max_videos: int = 50) -> list[str]:
        """Fetch recent video IDs from a channel's uploads playlist (1 unit per page)."""
        video_ids: list[str] = []
        page_token: str | None = None
        while len(video_ids) < max_videos:
            params: dict[str, Any] = {
                "part": "contentDetails",
                "playlistId": playlist_id,
                "maxResults": min(50, max_videos - len(video_ids)),
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._get("playlistItems", params, cost=1)
            for item in data.get("items", []):
                vid = item.get("contentDetails", {}).get("videoId")
                if vid:
                    video_ids.append(vid)
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return video_ids[:max_videos]

    def fetch_video_details(self, video_ids: list[str]) -> list[dict[str, Any]]:
        """Batch fetch video metadata and engagement metrics (1 unit per 50 videos)."""
        items: list[dict[str, Any]] = []
        for i in range(0, len(video_ids), 50):
            batch = video_ids[i : i + 50]
            data = self._get(
                "videos",
                {
                    "part": "snippet,statistics,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": 50,
                },
                cost=1,
            )
            items.extend(data.get("items", []))
        return items


def collect_youtube_dataset(
    channels_per_category: int = 8,
    videos_per_channel: int = 50,
    output_path: Path = RAW_YOUTUBE_FILE,
) -> dict[str, Any]:
    """Run end-to-end YouTube Data API v3 collection and persist raw JSON."""
    api_key = get_youtube_api_key()
    if not api_key:
        raise EnvironmentError(
            "YOUTUBE_API_KEY is missing or still set to a placeholder in `.env`.\n"
            "1. Copy `.env.example` to `.env`\n"
            "2. Paste your YouTube Data API v3 key into `YOUTUBE_API_KEY=...`\n"
            "3. Re-run: python scripts/phase1_collect_data.py"
        )

    ensure_project_dirs()
    collector = YouTubeCollector(api_key=api_key)

    channel_category_map: dict[str, str] = {}
    for category, query in YOUTUBE_DISCOVERY_QUERIES.items():
        print(f"[Phase 1] Discovering up to {channels_per_category} channels for '{category}'...")
        discovered = collector.discover_channel_ids(query, max_channels=channels_per_category)
        added = 0
        for cid in discovered:
            if cid not in channel_category_map:
                channel_category_map[cid] = category
                added += 1
        print(f"          Found {len(discovered)} candidates ({added} unique added).")
        time.sleep(0.1)

    channel_ids = list(channel_category_map.keys())
    print(f"[Phase 1] Fetching metadata for {len(channel_ids)} unique channels...")
    channels_meta = collector.fetch_channel_metadata(channel_ids)
    print(f"          Eligible channels (visible subscribers + uploads): {len(channels_meta)}")

    collected_posts: list[dict[str, Any]] = []
    for idx, (cid, meta) in enumerate(channels_meta.items(), start=1):
        category = channel_category_map[cid]
        try:
            video_ids = collector.fetch_recent_video_ids(
                meta["uploads_playlist_id"], max_videos=videos_per_channel
            )
            videos = collector.fetch_video_details(video_ids)
        except Exception as exc:
            print(f"  [WARN] Skipping channel {idx}/{len(channels_meta)}: {exc}")
            continue

        for vid in videos:
            snippet = vid.get("snippet", {})
            stats = vid.get("statistics", {})
            details = vid.get("contentDetails", {})
            if "viewCount" not in stats:
                continue
            collected_posts.append(
                {
                    "raw_channel_id": cid,
                    "raw_channel_title": meta["raw_channel_title"],
                    "subscriber_count": meta["subscriber_count"],
                    "content_category": category,
                    "video_id": vid["id"],
                    "published_at": snippet.get("publishedAt"),
                    "title": snippet.get("title", ""),
                    "description": snippet.get("description", ""),
                    "duration": details.get("duration"),
                    "views": int(stats["viewCount"]),
                    "likes": int(stats["likeCount"]) if "likeCount" in stats else None,
                    "comments": int(stats["commentCount"]) if "commentCount" in stats else None,
                }
            )
        print(
            f"  [{idx:02d}/{len(channels_meta):02d}] category={category:<18} posts={len(videos):02d} "
            f"(quota used: {collector.quota_used})"
        )

    payload = {
        "source": "YouTube Data API v3",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "channels_requested_per_category": channels_per_category,
        "videos_requested_per_channel": videos_per_channel,
        "quota_units_used": collector.quota_used,
        "channel_count": len(channels_meta),
        "post_count": len(collected_posts),
        "posts": collected_posts,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[Phase 1 DONE] Saved {len(collected_posts)} real posts from {len(channels_meta)} channels "
        f"to {output_path} (estimated quota used: {collector.quota_used} / 10,000 units)."
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect real public YouTube creator post histories.")
    parser.add_argument("--channels-per-category", type=int, default=8)
    parser.add_argument("--videos-per-channel", type=int, default=50)
    parser.add_argument("--output", type=Path, default=RAW_YOUTUBE_FILE)
    args = parser.parse_args()

    collect_youtube_dataset(
        channels_per_category=args.channels_per_category,
        videos_per_channel=args.videos_per_channel,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
