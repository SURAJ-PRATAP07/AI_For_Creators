"""Automated Phase 1 tests: schema validation, anonymisation, and temporal leakage prevention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.feature_engineering import FEATURE_COLUMNS, build_features, split_chronological
from ml.preprocessing import (
    build_unified_dataset,
    generate_simulated_creator_prices,
    parse_iso8601_duration_seconds,
)
from utils.validation import validate_no_forbidden_features, validate_unified_schema


def _make_synthetic_raw_json(tmp_path: Path) -> Path:
    """Create a minimal raw YouTube JSON fixture strictly for unit testing logic."""
    posts = []
    base_time = pd.Timestamp("2025-01-01T10:00:00Z")
    for c_idx in range(1, 5):
        for p_idx in range(15):
            ts = base_time + pd.Timedelta(days=p_idx * 4 + c_idx)
            posts.append(
                {
                    "raw_channel_id": f"UC_TEST_{c_idx}",
                    "raw_channel_title": f"ChannelName{c_idx}",
                    "subscriber_count": 50_000 * c_idx,
                    "content_category": "skincare" if c_idx <= 2 else "fitness",
                    "video_id": f"vid_{c_idx}_{p_idx}",
                    "published_at": ts.isoformat(),
                    "title": f"Routine #{p_idx} by ChannelName{c_idx} #skincare",
                    "description": f"Helpful tips https://example.com/x #routine ?",
                    "duration": "PT55S" if p_idx % 2 == 0 else "PT8M10S",
                    "views": 10_000 + c_idx * 2_000 + p_idx * 300,
                    "likes": 500 + p_idx * 15,
                    "comments": 40 + p_idx * 2,
                }
            )
    raw_path = tmp_path / "raw_youtube.json"
    raw_path.write_text(json.dumps({"posts": posts}), encoding="utf-8")
    return raw_path


def test_parse_iso8601_duration() -> None:
    assert parse_iso8601_duration_seconds("PT45S") == 45
    assert parse_iso8601_duration_seconds("PT1M12S") == 72
    assert parse_iso8601_duration_seconds("PT1H2M3S") == 3723
    assert parse_iso8601_duration_seconds(None) is None


def test_unified_dataset_anonymisation_and_validation(tmp_path: Path) -> None:
    raw_path = _make_synthetic_raw_json(tmp_path)
    map_path = tmp_path / "private_map.json"
    df, report = build_unified_dataset(raw_path, creator_map_output=map_path)

    assert report["clean_post_count"] == 60
    assert report["clean_creator_count"] == 4
    assert map_path.exists()

    val_summary = validate_unified_schema(df)
    assert val_summary["anonymised"] is True
    # Confirm raw channel names and URLs were scrubbed from captions.
    assert not df["caption"].str.contains("ChannelName").any()
    assert not df["caption"].str.contains("https://").any()


def test_feature_list_excludes_forbidden_same_post_columns() -> None:
    validate_no_forbidden_features(FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="Temporal data leakage"):
        validate_no_forbidden_features(["lag_1_views", "views"])


def test_no_temporal_leakage_under_future_perturbation(tmp_path: Path) -> None:
    """Perturbing future post targets must NEVER change features of earlier posts."""
    raw_path = _make_synthetic_raw_json(tmp_path)
    df, _ = build_unified_dataset(raw_path, creator_map_output=tmp_path / "map.json")

    features_clean = build_features(df)

    # Corrupt the last 20% of posts massively.
    cutoff_ts = df["post_date"].quantile(0.80)
    df_corrupted = df.copy()
    mask = df_corrupted["post_date"] >= cutoff_ts
    df_corrupted.loc[mask, "views"] = df_corrupted.loc[mask, "views"] * 9999.0
    df_corrupted.loc[mask, "likes"] = df_corrupted.loc[mask, "likes"] * 9999.0
    df_corrupted.loc[mask, "comments"] = df_corrupted.loc[mask, "comments"] * 9999.0
    df_corrupted.loc[mask, "engagement_rate"] = 50.0

    features_corrupted = build_features(df_corrupted)

    # Every row strictly BEFORE cutoff_ts must have identical pre-publication features.
    early_clean = features_clean[features_clean["post_date"] < cutoff_ts].reset_index(drop=True)
    early_corrupted = features_corrupted[features_corrupted["post_date"] < cutoff_ts].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        early_clean[FEATURE_COLUMNS],
        early_corrupted[FEATURE_COLUMNS],
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )


def test_chronological_split_and_simulated_prices(tmp_path: Path) -> None:
    raw_path = _make_synthetic_raw_json(tmp_path)
    df, _ = build_unified_dataset(raw_path, creator_map_output=tmp_path / "map.json")
    features = build_features(df)
    train_df, val_df, test_df, split_info = split_chronological(features)

    assert train_df["post_date"].max() <= val_df["post_date"].min()
    assert val_df["post_date"].max() <= test_df["post_date"].min()
    assert int(split_info["train_rows"]) + int(split_info["val_rows"]) + int(split_info["test_rows"]) > 0

    prices = generate_simulated_creator_prices(df, cutoff_date=test_df["post_date"].min())
    assert len(prices) == 4
    assert (prices["price_source"] == "SIMULATED").all()
    assert (prices["estimated_price_inr"] >= 20_000).all()
    assert np.isfinite(prices["estimated_price_inr"]).all()
