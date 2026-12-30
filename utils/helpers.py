"""Shared helpers, pipeline orchestrator, formatters, and Streamlit UI styling."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pandas as pd

from agents.campaign_auditor import CampaignAuditorAgent
from agents.conflict_resolver import ConflictResolverEngine
from agents.influencer_intel import InfluencerIntelAgent
from agents.trend_scout import TrendScoutAgent
from llm.goal_parser import CampaignBrief
from optimisation.budget_optimizer import optimise_campaign_budget
from optimisation.constraints import OptimisationConfig
from utils.config import (
    EDA_SUMMARY_JSON,
    FEATURES_CSV,
    MODELS_DIR,
    SIMULATED_PRICES_CSV,
    UNIFIED_POSTS_CSV,
)


def format_inr(amount: float | int) -> str:
    """Format INR cleanly (Indian grouping style for lakhs/crores)."""
    val = int(round(float(amount)))
    neg = val < 0
    s = str(abs(val))
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        s = ",".join(reversed(groups)) + "," + last3
    return f"{'-' if neg else ''}₹{s}"


def format_compact(value: float | int) -> str:
    """Compact human-readable counts (e.g., 4.87M, 75.9K)."""
    val = float(value)
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.1f}K"
    return f"{val:,.0f}"


def _get_cache_decorators():
    """Return Streamlit cache decorators inside a Streamlit runtime, else no-op decorators."""
    try:
        import streamlit as st  # type: ignore

        return st.cache_data(show_spinner=False), st.cache_resource(show_spinner=False)
    except Exception:
        noop = lambda fn: fn  # noqa: E731
        return noop, noop


_cache_data, _cache_resource = _get_cache_decorators()


@_cache_data
def load_data_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed anonymised dataset, leakage-free features, and simulated prices.

    Uses CSV for Python-version safety and module-level `@st.cache_data` so
    datasets are read only once per Streamlit server process.
    """
    unified_df = pd.read_csv(UNIFIED_POSTS_CSV)
    unified_df["post_date"] = pd.to_datetime(unified_df["post_date"], utc=True)
    features_df = pd.read_csv(FEATURES_CSV)
    features_df["post_date"] = pd.to_datetime(features_df["post_date"], utc=True)
    prices_df = pd.read_csv(SIMULATED_PRICES_CSV)
    return unified_df, features_df, prices_df


@_cache_resource
def _get_cached_intel_agent() -> InfluencerIntelAgent:
    """Load the ~19 MB trained ML models once per Streamlit server process."""
    return InfluencerIntelAgent()


@_cache_data
def _get_cached_trends(row_count: int, max_date_str: str) -> dict[str, Any]:
    """Compute Trend Scout category time-series once per immutable dataset snapshot."""
    unified_df, _, _ = load_data_bundle()
    return TrendScoutAgent().analyze(unified_df)


@_cache_data
def _get_cached_intel_predictions(row_count: int, model_version: str) -> dict[str, Any]:
    """Run batch ML inference for all 58 creators once per model version & dataset."""
    _, features_df, _ = load_data_bundle()
    return _get_cached_intel_agent().predict_creators(features_df)


@_cache_data
def load_evaluation_artifacts() -> dict[str, Any]:
    """Load saved Phase 1–4 JSON evaluation reports for Screen 5 (cached once)."""
    out: dict[str, Any] = {}
    for key, path in (
        ("eda", EDA_SUMMARY_JSON),
        ("eval", MODELS_DIR / "evaluation_report.json"),
        ("baseline", MODELS_DIR / "baseline_snapshot.json"),
        ("experiments", MODELS_DIR / "experiment_report.json"),
        ("meta", MODELS_DIR / "model_metadata.json"),
        ("backtest", MODELS_DIR / "backtest_report.json"),
    ):
        if path.exists():
            out[key] = json.loads(path.read_text(encoding="utf-8"))
        else:
            out[key] = None
    return out


def run_full_campaign_pipeline(
    brief: CampaignBrief,
    unified_df: pd.DataFrame | None = None,
    features_df: pd.DataFrame | None = None,
    prices_df: pd.DataFrame | None = None,
    scoring_weights: dict[str, float] | None = None,
    max_posts_per_creator: int = 3,
    max_budget_share: float = 0.35,
    min_distinct_creators: int = 3,
    risk_aversion_lambda: float = 0.0,
    sponsored_adjustment: float = 1.0,
) -> dict[str, Any]:
    """Execute Trend Scout + Influencer Intel + Campaign Auditor + Conflict Resolver + MILP Optimiser."""
    using_default_bundle = unified_df is None and features_df is None and prices_df is None
    if unified_df is None or features_df is None or prices_df is None:
        unified_df, features_df, prices_df = load_data_bundle()

    if using_default_bundle:
        max_dt = str(pd.to_datetime(unified_df["post_date"], utc=True).max())
        trends = _get_cached_trends(len(unified_df), max_dt)
        model_ver = _get_cached_intel_agent().model_version
        intel_preds = _get_cached_intel_predictions(len(features_df), model_ver)
    else:
        trends = TrendScoutAgent().analyze(unified_df)
        intel_preds = _get_cached_intel_agent().predict_creators(features_df)
    audits = CampaignAuditorAgent().audit(
        unified_df,
        brief_text=f"{brief.product} {brief.target_audience} {brief.raw_prompt}",
        preferred_categories=brief.preferred_categories,
    )
    resolver = ConflictResolverEngine(weights=scoring_weights)
    scored = resolver.resolve(
        trend_reports=trends,
        intel_predictions=intel_preds,
        audit_reports=audits,
        prices_df=prices_df,
        objective=brief.objective,
        risk_tolerance=brief.risk_tolerance,
        excluded_creators=brief.excluded_creators,
        category_focus_boost=brief.category_focus_boost,
    )
    plan = optimise_campaign_budget(
        scored,
        OptimisationConfig(
            budget_inr=brief.budget_inr,
            objective=brief.objective,
            max_posts_per_creator=max_posts_per_creator,
            max_budget_share_per_creator=max_budget_share,
            min_distinct_creators=min_distinct_creators,
            risk_aversion_lambda=risk_aversion_lambda,
            sponsored_adjustment=sponsored_adjustment,
            risk_tolerance=brief.risk_tolerance,
        ),
    )

    return {
        "run_id": f"run-{uuid4().hex[:8]}",
        "brief": brief.to_dict(),
        "trends": {k: v.to_dict() for k, v in trends.items()},
        "scored_creators": [c.to_dict() for c in scored],
        "plan": plan.to_dict(),
    }


def apply_app_theme() -> None:
    """Inject subtle, clean SaaS styling consistently across all Streamlit pages."""
    import streamlit as st  # type: ignore

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
            max-width: 1240px;
        }
        .sir-hero {
            background: linear-gradient(125deg, #0F172A 0%, #1E293B 60%, #0D9488 100%);
            color: #F8FAFC;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
        }
        .sir-hero h1 { margin: 0 0 0.35rem 0; font-size: 2rem; font-weight: 700; color: #FFFFFF; }
        .sir-hero p { margin: 0; font-size: 1rem; color: #CBD5E1; }
        .sir-badge {
            display: inline-block;
            background: #FEF3C7;
            color: #92400E;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .sir-badge-ok {
            display: inline-block;
            background: #CCFBF1;
            color: #115E59;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        div[data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.8rem 1rem;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            white-space: normal !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
            color: #0F172A !important;
            font-weight: 700 !important;
            font-size: 1.65rem !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricDelta"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
            color: #0F766E !important;
            font-weight: 600 !important;
            white-space: normal !important;
        }
        /* Keep primary buttons teal with crisp white labels */
        button[kind="primary"] {
            background-color: #0D9488 !important;
            border-color: #0D9488 !important;
            color: #FFFFFF !important;
        }
        button[kind="primary"]:hover {
            background-color: #0F766E !important;
            border-color: #0F766E !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_active_run_in_session() -> dict[str, Any] | None:
    """Hydrate `st.session_state['active_run']` from SQLite on fresh page load."""
    import streamlit as st  # type: ignore

    from utils.database import load_latest_run

    if "active_run" not in st.session_state or st.session_state["active_run"] is None:
        latest = load_latest_run()
        if latest:
            st.session_state["active_run"] = latest
    return st.session_state.get("active_run")
