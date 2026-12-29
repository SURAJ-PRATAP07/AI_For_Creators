"""Data validation and leakage-safety checks for AI_For_Creators.

All validation failures raise explicit errors or appear transparently in
returned quality reports — errors are never silently ignored.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from utils.config import FORBIDDEN_SAME_POST_FEATURES, UNIFIED_COLUMNS

ANONYMISED_CREATOR_RE = re.compile(r"^CR_\d{3,}$")


def validate_unified_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Validate that `df` conforms to the unified post dataset schema.

    Raises:
        ValueError: If required columns are missing or critical invariants fail.
    """
    missing_cols = [c for c in UNIFIED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Unified dataset missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Unified dataset is empty after preprocessing.")

    # Check creator anonymisation format.
    bad_ids = [
        cid for cid in df["creator_id"].astype(str).unique() if not ANONYMISED_CREATOR_RE.match(cid)
    ]
    if bad_ids:
        raise ValueError(
            f"Non-anonymised creator_id values detected (expected CR_001 format): {bad_ids[:5]}"
        )

    # Check duplicates on (platform, post_id).
    dup_count = int(df.duplicated(subset=["platform", "post_id"]).sum())
    if dup_count > 0:
        raise ValueError(f"Duplicate (platform, post_id) rows detected: {dup_count}")

    # Check timestamps.
    parsed_dates = pd.to_datetime(df["post_date"], utc=True, errors="coerce")
    null_dates = int(parsed_dates.isna().sum())
    if null_dates > 0:
        raise ValueError(f"Unparseable or missing post_date values: {null_dates}")

    # Check non-negative numeric metrics.
    for col in ("views", "likes", "comments"):
        neg_count = int((df[col].fillna(0) < 0).sum())
        if neg_count > 0:
            raise ValueError(f"Negative values detected in '{col}': {neg_count}")

    # Check engagement rate bounds (allow slight tolerance for platform rounding).
    invalid_er = int((df["engagement_rate"].fillna(0) < 0).sum())
    if invalid_er > 0:
        raise ValueError(f"Negative engagement_rate values detected: {invalid_er}")

    # Missing value summary (informational, not necessarily fatal for nullable cols).
    missing_summary = {col: int(df[col].isna().sum()) for col in UNIFIED_COLUMNS}

    return {
        "row_count": int(len(df)),
        "creator_count": int(df["creator_id"].nunique()),
        "platforms": sorted(df["platform"].astype(str).unique().tolist()),
        "categories": df["content_category"].value_counts().to_dict(),
        "formats": df["content_format"].value_counts().to_dict(),
        "date_min": parsed_dates.min().isoformat(),
        "date_max": parsed_dates.max().isoformat(),
        "missing_counts": missing_summary,
        "duplicate_count": dup_count,
        "anonymised": True,
    }


def validate_no_forbidden_features(feature_columns: list[str]) -> None:
    """Ensure same-post post-publication target columns never enter ML feature matrix `X`."""
    leaked = sorted(set(feature_columns).intersection(FORBIDDEN_SAME_POST_FEATURES))
    if leaked:
        raise ValueError(
            f"Temporal data leakage detected! Forbidden same-post columns in features: {leaked}"
        )


def validate_chronological_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, str]:
    """Verify strict chronological ordering: train <= val <= test."""
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if part.empty:
            raise ValueError(f"Chronological split '{name}' is empty.")

    train_max = pd.to_datetime(train_df["post_date"], utc=True).max()
    val_min = pd.to_datetime(val_df["post_date"], utc=True).min()
    val_max = pd.to_datetime(val_df["post_date"], utc=True).max()
    test_min = pd.to_datetime(test_df["post_date"], utc=True).min()
    test_max = pd.to_datetime(test_df["post_date"], utc=True).max()
    train_min = pd.to_datetime(train_df["post_date"], utc=True).min()

    if train_max > val_min:
        raise ValueError(f"Temporal overlap between train (max={train_max}) and val (min={val_min}).")
    if val_max > test_min:
        raise ValueError(f"Temporal overlap between val (max={val_max}) and test (min={test_min}).")

    return {
        "train_range": f"{train_min.isoformat()} -> {train_max.isoformat()}",
        "val_range": f"{val_min.isoformat()} -> {val_max.isoformat()}",
        "test_range": f"{test_min.isoformat()} -> {test_max.isoformat()}",
    }
