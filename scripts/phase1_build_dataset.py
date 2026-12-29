"""PHASE 1 — Step 2: Clean, anonymise, validate, engineer features, and run EDA.

Reads raw collected JSON from `data/raw/youtube_posts_raw.json`, produces:
- `data/processed/posts_unified.csv` & `.parquet` (anonymised unified schema)
- `data/processed/posts_features.csv` & `.parquet` (leakage-free ML feature table)
- `data/processed/creator_prices_simulated.csv` (explicitly labelled SIMULATED)
- `data/processed/eda_summary.json` (dataset stats & quality audit)

Usage:
    python scripts/phase1_build_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_engineering import FEATURE_COLUMNS, build_features, split_chronological  # noqa: E402
from ml.preprocessing import build_unified_dataset, generate_simulated_creator_prices  # noqa: E402
from utils.config import (  # noqa: E402
    EDA_SUMMARY_JSON,
    FEATURES_CSV,
    FEATURES_PARQUET,
    RAW_YOUTUBE_FILE,
    SIMULATED_PRICES_CSV,
    UNIFIED_POSTS_CSV,
    UNIFIED_POSTS_PARQUET,
    ensure_project_dirs,
)
from utils.validation import validate_no_forbidden_features, validate_unified_schema  # noqa: E402


def run_phase1_pipeline(
    raw_input: Path = RAW_YOUTUBE_FILE,
    min_posts_per_creator: int = 10,
) -> dict:
    """Execute complete Phase 1 dataset preparation and EDA audit."""
    ensure_project_dirs()

    print(f"[Phase 1] Cleaning & anonymising raw posts from {raw_input}...")
    unified_df, cleaning_report = build_unified_dataset(
        raw_json_path=raw_input,
        min_posts_per_creator=min_posts_per_creator,
    )

    print("[Phase 1] Validating unified schema & anonymisation...")
    validation_report = validate_unified_schema(unified_df)

    print("[Phase 1] Engineering strictly lagged pre-publication features...")
    validate_no_forbidden_features(FEATURE_COLUMNS)
    features_df = build_features(unified_df)

    print("[Phase 1] Verifying chronological train/val/test split integrity...")
    _, _, _, split_info = split_chronological(features_df)

    print("[Phase 1] Generating SIMULATED INR creator pricing table...")
    prices_df = generate_simulated_creator_prices(unified_df)

    # Save processed outputs (Parquet + CSV for easy teammate inspection).
    unified_df.to_csv(UNIFIED_POSTS_CSV, index=False)
    unified_df.to_parquet(UNIFIED_POSTS_PARQUET, index=False)
    features_df.to_csv(FEATURES_CSV, index=False)
    features_df.to_parquet(FEATURES_PARQUET, index=False)
    prices_df.to_csv(SIMULATED_PRICES_CSV, index=False)

    # Compute honest EDA summary.
    posts_per_creator = unified_df.groupby("creator_id").size()
    eda_summary = {
        "cleaning_report": cleaning_report,
        "validation_report": validation_report,
        "chronological_split_preview": split_info,
        "feature_columns": FEATURE_COLUMNS,
        "metric_distributions": {
            "views": {
                "min": float(unified_df["views"].min()),
                "median": float(unified_df["views"].median()),
                "mean": float(unified_df["views"].mean()),
                "p90": float(unified_df["views"].quantile(0.90)),
                "max": float(unified_df["views"].max()),
            },
            "likes": {
                "min": float(unified_df["likes"].min()),
                "median": float(unified_df["likes"].median()),
                "mean": float(unified_df["likes"].mean()),
                "max": float(unified_df["likes"].max()),
            },
            "comments": {
                "min": float(unified_df["comments"].min()),
                "median": float(unified_df["comments"].median()),
                "mean": float(unified_df["comments"].mean()),
                "max": float(unified_df["comments"].max()),
            },
            "engagement_rate": {
                "median": float(unified_df["engagement_rate"].median()),
                "mean": float(unified_df["engagement_rate"].mean()),
                "p90": float(unified_df["engagement_rate"].quantile(0.90)),
            },
            "posts_per_creator": {
                "min": int(posts_per_creator.min()),
                "median": float(posts_per_creator.median()),
                "max": int(posts_per_creator.max()),
            },
        },
        "simulated_prices_summary": {
            "label": "SIMULATED",
            "creator_count": int(len(prices_df)),
            "min_inr": int(prices_df["estimated_price_inr"].min()),
            "median_inr": float(prices_df["estimated_price_inr"].median()),
            "max_inr": int(prices_df["estimated_price_inr"].max()),
        },
    }
    EDA_SUMMARY_JSON.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    print("\n[Phase 1 DONE] Outputs written:")
    print(f"  - Unified dataset : {UNIFIED_POSTS_CSV} ({len(unified_df)} rows, {unified_df['creator_id'].nunique()} creators)")
    print(f"  - Feature matrix  : {FEATURES_PARQUET} ({len(FEATURE_COLUMNS)} leakage-free features)")
    print(f"  - Simulated prices: {SIMULATED_PRICES_CSV} (labelled SIMULATED)")
    print(f"  - EDA summary     : {EDA_SUMMARY_JSON}")
    print(f"  - Chronological   : train={split_info['train_rows']} | val={split_info['val_rows']} | test={split_info['test_rows']}")
    return eda_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anonymised unified dataset and leakage-free features.")
    parser.add_argument("--raw-input", type=Path, default=RAW_YOUTUBE_FILE)
    parser.add_argument("--min-posts-per-creator", type=int, default=10)
    args = parser.parse_args()
    run_phase1_pipeline(raw_input=args.raw_input, min_posts_per_creator=args.min_posts_per_creator)


if __name__ == "__main__":
    main()
