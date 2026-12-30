"""Unit tests for merged proof-before-spend modules: privacy, time_machine, and breaking_points."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.conflict_resolver import ScoredCreator
from ml.feature_engineering import build_features
from ml.time_machine import run_time_machine, summarise_folds
from optimisation.breaking_points import breaking_point
from optimisation.constraints import OptimisationConfig
from utils.privacy import public_safe


def test_public_safe_preserves_domain_terms_and_filters_immature() -> None:
    df = pd.DataFrame(
        [
            {
                "creator_id": "CR_001",
                "post_id": "raw_old_1",
                "post_date": "2026-10-01T14:37:12Z",
                "follower_count": 123_456.0,
                "caption": "Best niacinamide serum & SPF sunscreen for acne prone skin",
            },
            {
                "creator_id": "CR_001",
                "post_id": "raw_new_1",
                "post_date": "2026-12-20T10:00:00Z",
                "follower_count": 123_456.0,
                "caption": "Brand new immature video",
            },
        ]
    )
    out = public_safe(df, collected_at="2026-12-29T00:00:00Z", min_age_days=30)
    assert len(out) == 1
    assert out.loc[0, "post_id"].startswith("P")
    assert out.loc[0, "post_id"] != "raw_old_1"
    assert out.loc[0, "post_date"].minute == 0
    assert out.loc[0, "follower_count"] == 120_000.0
    caption = out.loc[0, "caption"]
    assert "niacinamide" in caption and "serum" in caption and "spf" in caption and "sunscreen" in caption


def test_breaking_point_forwards_constraints_and_reports_replacement() -> None:
    creators = [
        ScoredCreator(
            creator_id=f"CR_00{i}",
            content_category="skincare" if i % 2 == 0 else "beauty",
            dominant_format="video",
            follower_count_snapshot=50_000,
            estimated_price_inr=100_000,
            price_source="SIMULATED",
            trend_score=70.0,
            momentum_label="stable",
            trend_confidence="high",
            predicted_views=50_000 + i * 5_000,
            views_low_80=20_000,
            views_high_80=100_000,
            predicted_engagement=3_000 - i * 250,
            eng_low_80=1_000,
            eng_high_80=6_000,
            delta_views_vs_avg_pct=0.0,
            delta_eng_vs_avg_pct=0.0,
            intel_confidence="high",
            relative_uncertainty=1.0,
            value_per_lakh_inr=3_000 - i * 250,
            audit_risk_score=15.0,
            brand_relevance_score=80.0,
            data_sufficiency="sufficient",
            risk_flags=[],
            composite_score=75.0 - i * 3,
            recommendation_confidence="high",
            agent_conflict=False,
            conflict_reason="aligned",
            eligible=True,
            ineligibility_reason="",
            rationale="test",
        )
        for i in range(1, 6)
    ]
    cfg = OptimisationConfig(
        budget_inr=300_000,
        objective="engagement",
        max_posts_per_creator=1,
        max_budget_share_per_creator=0.5,
        min_distinct_creators=3,
        max_category_spend_share=None,
    )
    res = breaking_point(creators, cfg, "CR_001")
    assert res["prediction_drop_pct"] is not None
    assert res["fee_rise_pct"] is not None
    assert len(res["drop_replacements"]) >= 1


def test_time_machine_equal_picks_and_summary() -> None:
    rng = np.random.default_rng(7)
    rows = []
    base = pd.Timestamp("2026-01-01T10:00:00Z")
    for c_idx in range(1, 8):
        for p_idx in range(18):
            ts = base + pd.Timedelta(days=p_idx * 10 + c_idx)
            views = max(1_000.0, 20_000 * c_idx + rng.normal(0, 1_500))
            likes = views * (0.04 if c_idx % 2 == 0 else 0.02)
            comments = views * 0.004
            rows.append(
                {
                    "creator_id": f"CR_{c_idx:03d}",
                    "platform": "youtube",
                    "post_id": f"p_{c_idx}_{p_idx}",
                    "post_date": ts,
                    "follower_count": float(30_000 * c_idx),
                    "content_category": "skincare" if c_idx <= 4 else "beauty",
                    "content_format": "video",
                    "caption": "skincare sunscreen routine",
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "shares": np.nan,
                    "engagement_rate": (likes + comments) / views,
                }
            )
    unified = pd.DataFrame(rows)
    features = build_features(unified)
    fold = run_time_machine(features, unified, q=0.7, budget=1_000_000, k=5)
    for strat in ("model_rf", "model_hgb", "recent_average", "most_followed"):
        assert len(fold["strategies"][strat]["picks"]) == 5
        assert fold["strategies"][strat]["spend_inr"] <= 1_000_000

    summary = summarise_folds([fold])
    assert summary["windows_total"] == 1
