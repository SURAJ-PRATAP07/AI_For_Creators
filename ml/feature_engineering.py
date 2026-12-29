"""Leakage-free pre-publication feature engineering and chronological splitting.

Every historical statistic for post `t` of creator `c` is strictly computed from
posts published **strictly before** post `t` using `.shift(1)` inside each creator
group. Same-post `views`, `likes`, `comments`, `shares`, and `engagement_rate`
are targets only and never appear in the feature list `FEATURE_COLUMNS`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.config import TRAIN_SPLIT_RATIO, VAL_SPLIT_RATIO
from utils.validation import validate_chronological_split, validate_no_forbidden_features

# Numeric & categorical features strictly available BEFORE a post goes live.
NUMERIC_FEATURE_COLUMNS: list[str] = [
    "follower_count",
    "prior_post_count",
    "fmt_prior_post_count",
    "lag_1_views",
    "lag_2_views",
    "lag_3_views",
    "rolling_3_mean_views",
    "rolling_5_mean_views",
    "rolling_5_median_views",
    "rolling_10_median_views",
    "rolling_5_std_views",
    "fmt_rolling_5_mean_views",
    "fmt_rolling_5_median_views",
    "recent_cv_views",
    "lag1_to_med5_views_ratio",
    "views_to_followers_ratio_lag",
    "lag_1_likes",
    "lag_1_comments",
    "lag_1_engagement",
    "lag_1_engagement_rate",
    "rolling_5_mean_engagement",
    "rolling_10_median_engagement",
    "fmt_rolling_5_mean_engagement",
    "rolling_5_mean_engagement_rate",
    "days_since_prev_post",
    "creator_view_trend_slope",
    "post_dayofweek",
    "post_month",
    "post_hour",
    "caption_length",
    "hashtag_count",
    "has_question_mark",
]

CATEGORICAL_FEATURE_COLUMNS: list[str] = [
    "content_category",
    "content_format",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


def _compute_log_slope(values: pd.Series) -> float:
    """Ordinary least-squares slope of log1p(views) over the prior window."""
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) < 3:
        return 0.0
    x = np.arange(len(clean), dtype=float)
    y = np.log1p(np.maximum(clean, 0.0))
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, y - y.mean()) / denom)


def build_features(unified_df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly lagged pre-publication features for every post.

    Args:
        unified_df: Cleaned unified DataFrame conforming to `UNIFIED_COLUMNS`.

    Returns:
        DataFrame sorted chronologically with original columns, targets
        (`target_views`, `target_engagement`), and `FEATURE_COLUMNS`.
    """
    validate_no_forbidden_features(FEATURE_COLUMNS)

    df = unified_df.copy()
    df["post_date"] = pd.to_datetime(df["post_date"], utc=True)
    # Deterministic chronological sort guarantees shift(1) only looks backwards in time.
    df = df.sort_values(["creator_id", "post_date", "post_id"]).reset_index(drop=True)

    # Post-publication targets (never included in FEATURE_COLUMNS).
    df["target_views"] = df["views"].astype(float)
    df["target_engagement"] = (
        df["likes"].fillna(0).astype(float)
        + df["comments"].fillna(0).astype(float)
        + df["shares"].fillna(0).astype(float)
    )

    # Helper column for strict past-only lags (post-publication of *previous* posts).
    df["_prev_views"] = df.groupby("creator_id")["views"].shift(1)
    df["_prev_likes"] = df.groupby("creator_id")["likes"].shift(1)
    df["_prev_comments"] = df.groupby("creator_id")["comments"].shift(1)
    df["_prev_engagement"] = df.groupby("creator_id")["target_engagement"].shift(1)
    df["_prev_er"] = df.groupby("creator_id")["engagement_rate"].shift(1)
    df["_prev_date"] = df.groupby("creator_id")["post_date"].shift(1)

    # Explicit lags
    df["lag_1_views"] = df["_prev_views"]
    df["lag_2_views"] = df.groupby("creator_id")["views"].shift(2)
    df["lag_3_views"] = df.groupby("creator_id")["views"].shift(3)
    df["lag_1_likes"] = df["_prev_likes"]
    df["lag_1_comments"] = df["_prev_comments"]
    df["lag_1_engagement"] = df["_prev_engagement"]
    df["lag_1_engagement_rate"] = df["_prev_er"]

    # Prior post count (0 for a creator's very first observed post).
    df["prior_post_count"] = df.groupby("creator_id").cumcount().astype(float)

    # Rolling aggregations computed strictly on shifted (_prev_*) series.
    grp_prev_views = df.groupby("creator_id")["_prev_views"]
    df["rolling_3_mean_views"] = grp_prev_views.transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["rolling_5_mean_views"] = grp_prev_views.transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["rolling_5_median_views"] = grp_prev_views.transform(lambda s: s.rolling(5, min_periods=1).median())
    df["rolling_10_median_views"] = grp_prev_views.transform(lambda s: s.rolling(10, min_periods=1).median())
    df["rolling_5_std_views"] = grp_prev_views.transform(lambda s: s.rolling(5, min_periods=2).std()).fillna(0.0)

    df["rolling_5_mean_engagement"] = df.groupby("creator_id")["_prev_engagement"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["rolling_10_median_engagement"] = df.groupby("creator_id")["_prev_engagement"].transform(
        lambda s: s.rolling(10, min_periods=1).median()
    )
    df["rolling_5_mean_engagement_rate"] = df.groupby("creator_id")["_prev_er"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )

    # Format-specific lagged history (YouTube Shorts vs. long-form videos differ ~3x in median views).
    df["_prev_fmt_views"] = df.groupby(["creator_id", "content_format"])["views"].shift(1)
    df["_prev_fmt_eng"] = df.groupby(["creator_id", "content_format"])["target_engagement"].shift(1)
    df["fmt_prior_post_count"] = df.groupby(["creator_id", "content_format"]).cumcount().astype(float)
    df["fmt_rolling_5_mean_views"] = df.groupby(["creator_id", "content_format"])["_prev_fmt_views"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["fmt_rolling_5_median_views"] = df.groupby(["creator_id", "content_format"])["_prev_fmt_views"].transform(
        lambda s: s.rolling(5, min_periods=1).median()
    )
    df["fmt_rolling_5_mean_engagement"] = df.groupby(["creator_id", "content_format"])["_prev_fmt_eng"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )

    # Pre-publication stability & momentum ratios.
    df["recent_cv_views"] = df["rolling_5_std_views"] / (df["rolling_5_mean_views"].fillna(0.0) + 1.0)
    df["lag1_to_med5_views_ratio"] = (
        df["lag_1_views"] / (df["rolling_5_median_views"].fillna(0.0) + 1.0)
    ).clip(lower=0.0, upper=20.0)
    df["views_to_followers_ratio_lag"] = (
        df["rolling_5_median_views"] / (df["follower_count"].fillna(0.0) + 1.0)
    ).clip(lower=0.0, upper=50.0)

    # Trend slope over the previous 6 posts (strictly shifted).
    df["creator_view_trend_slope"] = grp_prev_views.transform(
        lambda s: s.rolling(6, min_periods=3).apply(_compute_log_slope, raw=False)
    ).fillna(0.0)

    # Posting cadence feature (strictly past timestamp).
    delta_days = (df["post_date"] - df["_prev_date"]).dt.total_seconds() / 86400.0
    df["days_since_prev_post"] = delta_days.clip(lower=0.0)

    # Calendar features known at scheduled publish time.
    df["post_dayofweek"] = df["post_date"].dt.dayofweek.astype(float)
    df["post_month"] = df["post_date"].dt.month.astype(float)
    df["post_hour"] = df["post_date"].dt.hour.astype(float)

    # Text features available before publication.
    caption_series = df["caption"].fillna("").astype(str)
    df["caption_length"] = caption_series.str.len().astype(float)
    df["hashtag_count"] = caption_series.str.count(r"#\w+").astype(float)
    df["has_question_mark"] = caption_series.str.contains(r"\?", regex=True).astype(float)

    # Remove internal helper columns before returning.
    helper_cols = [c for c in df.columns if c.startswith("_prev_")]
    df = df.drop(columns=helper_cols)

    # Global chronological sort so downstream splits are cleanly time-ordered.
    df = df.sort_values(["post_date", "creator_id", "post_id"]).reset_index(drop=True)
    return df


def split_chronological(
    features_df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    val_ratio: float = VAL_SPLIT_RATIO,
    require_prior_post: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Split posts strictly chronologically by timestamp into train / val / test.

    Uses boundary timestamps rather than raw row slices so identical timestamps
    never straddle two splits.

    Args:
        features_df: Output of `build_features()`.
        train_ratio: Fraction of rows for training (oldest).
        val_ratio: Fraction of rows for validation (middle).
        require_prior_post: If True, filter out cold-start first posts (`prior_post_count == 0`)
            so every evaluated row has at least one real prior observation.

    Returns:
        `(train_df, val_df, test_df, split_info)`
    """
    df = features_df.copy()
    df["post_date"] = pd.to_datetime(df["post_date"], utc=True)

    if require_prior_post:
        df = df[df["prior_post_count"] >= 1].copy()

    df = df.sort_values(["post_date", "creator_id", "post_id"]).reset_index(drop=True)
    n = len(df)
    if n < 30:
        raise ValueError(f"Insufficient rows ({n}) for reliable chronological train/val/test split.")

    train_idx = int(n * train_ratio)
    val_idx = int(n * (train_ratio + val_ratio))

    train_cutoff = df.iloc[train_idx]["post_date"]
    val_cutoff = df.iloc[val_idx]["post_date"]

    train_df = df[df["post_date"] < train_cutoff].reset_index(drop=True)
    val_df = df[(df["post_date"] >= train_cutoff) & (df["post_date"] < val_cutoff)].reset_index(drop=True)
    test_df = df[df["post_date"] >= val_cutoff].reset_index(drop=True)

    split_info = validate_chronological_split(train_df, val_df, test_df)
    split_info["train_rows"] = str(len(train_df))
    split_info["val_rows"] = str(len(val_df))
    split_info["test_rows"] = str(len(test_df))
    return train_df, val_df, test_df, split_info
