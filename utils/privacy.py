"""Privacy-preserving caption filtering and immature-post cutoff for public datasets."""

from __future__ import annotations

import hashlib
import re
import secrets

import pandas as pd

# Default fallback if raw metadata lacks `collected_at_utc`.
COLLECTED_ON = pd.Timestamp("2026-12-29", tz="UTC")
MIN_AGE_DAYS = 30

# Expanded domain allowlist keeps privacy strong (no names/URLs/free text) while
# preserving high-signal brand-relevance vocabulary for Campaign Auditor TF-IDF.
TOPICS: set[str] = set(
    (
        "skincare sunscreen spf sunblock uv uva uvb serum niacinamide retinol vitamin "
        "moisturizer moisturiser cleanser toner exfoliate acne pimple oily dry sensitive "
        "glow glass skin barrier dermatologist dermat matte hydrating gel cream lotion "
        "beauty makeup lipstick foundation concealer blush eyeshadow mascara eyeliner "
        "primer bronzer highlighter gloss tint hair haircare shampoo conditioner scalp "
        "fragrance perfume bodycare fashion outfit style aesthetic GRWM haul lookbook "
        "routine morning night summer winter monsoon sweat waterproof affordable budget "
        "college campus hostel student university exam study desk dorm stationery "
        "lifestyle vlog daily day weekend productivity habit travel cafe food recipe "
        "healthy meal snack protein nutrition fitness gym workout cardio strength yoga "
        "running abs weight muscle wellness recovery water hydration energy "
        "tech phone smartphone laptop tablet earbuds headphones smartwatch camera "
        "gadget review unboxing benchmark battery gaming processor android iphone "
        "india indian desi hindi english youth genz teen authentic honest sponsored "
        "beginner tips hack comparison dupe test wear"
    )
    .lower()
    .split()
)

_SALT = secrets.token_hex(16)  # Ephemeral salt; never persisted so hashed IDs cannot be reversed.


def public_safe(
    df: pd.DataFrame,
    collected_at: str | pd.Timestamp | None = None,
    min_age_days: int = MIN_AGE_DAYS,
) -> pd.DataFrame:
    """Drop immature posts, round sensitive values, hash post IDs, and keep topic tokens only."""
    d = df.copy()
    cutoff_anchor = (
        pd.to_datetime(collected_at, utc=True) if collected_at is not None else COLLECTED_ON
    )
    when = pd.to_datetime(d["post_date"], utc=True)
    d = d[when <= cutoff_anchor - pd.Timedelta(days=min_age_days)].copy()
    d["post_date"] = pd.to_datetime(d["post_date"], utc=True).dt.floor("h")
    d["post_id"] = [
        "P" + hashlib.sha256((_SALT + str(x)).encode()).hexdigest()[:12] for x in d["post_id"]
    ]
    d["caption"] = [
        " ".join(w for w in re.findall(r"[a-z]+", str(c).lower()) if w in TOPICS)
        for c in d["caption"]
    ]
    d["follower_count"] = d["follower_count"].map(
        lambda v: float(f"{v:.2g}") if pd.notna(v) else v
    )
    return d.reset_index(drop=True)
