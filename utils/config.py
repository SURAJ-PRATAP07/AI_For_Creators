"""Central configuration, paths, schema definitions, and defaults for AI_For_Creators.

All secrets are loaded from environment variables (`.env`) or Streamlit secrets.
Never hardcode API keys or credentials in this module.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_DB_PATH = DATA_DIR / "spend_it_right.db"

# Canonical dataset filenames
RAW_YOUTUBE_FILE = RAW_DATA_DIR / "youtube_posts_raw.json"
RAW_CREATOR_MAP_FILE = RAW_DATA_DIR / "creator_id_map_private.json"  # Gitignored PII map
UNIFIED_POSTS_CSV = PROCESSED_DATA_DIR / "posts_unified.csv"
UNIFIED_POSTS_PARQUET = PROCESSED_DATA_DIR / "posts_unified.parquet"
FEATURES_PARQUET = PROCESSED_DATA_DIR / "posts_features.parquet"
FEATURES_CSV = PROCESSED_DATA_DIR / "posts_features.csv"
SIMULATED_PRICES_CSV = PROCESSED_DATA_DIR / "creator_prices_simulated.csv"
EDA_SUMMARY_JSON = PROCESSED_DATA_DIR / "eda_summary.json"

# ---------------------------------------------------------------------------
# Environment / Secret Loader
# ---------------------------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from environment variables or Streamlit secrets (if running in Streamlit)."""
    value = os.getenv(name)
    if value:
        return value.strip()

    try:
        import streamlit as st  # type: ignore

        if hasattr(st, "secrets") and name in st.secrets:
            secret_val = str(st.secrets[name]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Streamlit is optional for offline scripts/tests.
        pass

    return default


def get_youtube_api_key() -> str | None:
    """Return YOUTUBE_API_KEY from `.env` or environment, rejecting placeholder values."""
    key = get_secret("YOUTUBE_API_KEY")
    if not key or key.lower().startswith("your_"):
        return None
    return key


def get_llm_provider() -> str:
    """Return configured LLM provider ('gemini' or 'openai')."""
    return (get_secret("LLM_PROVIDER", "gemini") or "gemini").lower()


def get_gemini_model() -> str:
    """Return configured Gemini model name (verified working default for new keys)."""
    return get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite"


# ---------------------------------------------------------------------------
# Unified Dataset Schema (Source of Truth — matches PROJECT_GUIDE.md)
# ---------------------------------------------------------------------------
UNIFIED_COLUMNS: list[str] = [
    "creator_id",
    "platform",
    "post_id",
    "post_date",
    "follower_count",
    "content_category",
    "content_format",
    "caption",
    "views",
    "likes",
    "comments",
    "shares",
    "engagement_rate",
]

# Columns that contain post-publication outcome information and MUST NEVER be
# used as same-post input features for ML prediction.
FORBIDDEN_SAME_POST_FEATURES: set[str] = {
    "views",
    "likes",
    "comments",
    "shares",
    "engagement",
    "engagement_rate",
}

# ---------------------------------------------------------------------------
# YouTube Category Discovery Queries (Phase 1 Real Data Collection)
# Balanced around skincare/beauty/college/lifestyle + adjacent contrast topics
# so Trend Scout and Campaign Auditor relevance scoring have real contrast.
# ---------------------------------------------------------------------------
YOUTUBE_DISCOVERY_QUERIES: dict[str, str] = {
    "skincare": "skincare routine india college sunscreen",
    "beauty": "makeup skincare tips india",
    "college_lifestyle": "college vlog india student lifestyle",
    "lifestyle": "daily vlog india lifestyle routine",
    "fitness": "fitness workout india college students",
    "tech_gadgets": "tech review smartphones india",
}

# ---------------------------------------------------------------------------
# Configurable Multi-Agent Scoring & Eligibility Weights
# (Documented starting defaults — NOT treated as fixed truth; tunable in UI/eval)
# ---------------------------------------------------------------------------
DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "w_intel": 0.35,          # Predicted performance (views/engagement per INR)
    "w_trend": 0.15,          # Trend Scout category momentum score
    "w_relevance": 0.25,      # Campaign Auditor brand-content relevance
    "w_risk": 0.15,           # Penalty for Campaign Auditor anomaly risk
    "w_uncertainty": 0.05,    # Penalty for wide prediction intervals
    "w_insufficiency": 0.05,  # Penalty for limited historical post count
}

DEFAULT_ELIGIBILITY_RULES: dict[str, Any] = {
    "min_historical_posts": 5,
    "min_brand_relevance": 10.0,   # 0–100 scale
    "max_risk_by_tolerance": {
        "low": 40.0,
        "medium": 70.0,
        "high": 90.0,
    },
    "max_budget_share_per_creator": 0.35,
    "max_posts_per_creator": 3,
}

# ---------------------------------------------------------------------------
# Simulated Creator Pricing Assumptions (Explicitly Labelled SIMULATED)
# Real brand-deal rates are private and not exposed by public APIs.
# Formula estimates INR fee per sponsored YouTube integration from tier +
# historical median views (CPV benchmark scaled for Indian creator market).
# ---------------------------------------------------------------------------
PRICE_LABEL_SIMULATED = "SIMULATED"
SIMULATED_PRICING_CONFIG: dict[str, Any] = {
    "base_fee_inr": 15_000,
    "cpv_rate_inr": 0.55,          # INR per historical median view
    "follower_fee_per_1k_inr": 65, # INR per 1,000 subscribers
    "min_fee_inr": 20_000,
    "max_fee_inr": 350_000,
    "round_to_inr": 5_000,
}

# Chronological split fractions (oldest -> newest)
TRAIN_SPLIT_RATIO = 0.70
VAL_SPLIT_RATIO = 0.15
# Remaining 0.15 is the strictly unseen chronological test set.


def ensure_project_dirs() -> None:
    """Create required runtime directories if they do not already exist."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR, MODELS_DIR, DOCS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
