"""Automated Phase 3 tests: Trend Scout, Campaign Auditor, Conflict Resolver."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.campaign_auditor import AuditReport, CampaignAuditorAgent
from agents.conflict_resolver import ConflictResolverEngine
from agents.influencer_intel import CreatorPrediction
from agents.trend_scout import TrendReport, TrendScoutAgent


def _make_agent_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    base = pd.Timestamp("2026-08-01T10:00:00Z")
    for c_idx in range(1, 7):
        cat = "skincare" if c_idx <= 3 else "tech_gadgets"
        for p_idx in range(16):
            ts = base + pd.Timedelta(days=p_idx * 7)
            growth = 1.0 + 0.08 * p_idx if cat == "skincare" else 1.0 - 0.02 * p_idx
            views = max(1_000.0, 20_000 * growth + rng.normal(0, 1_500))
            if c_idx == 3 and p_idx == 15:
                # Inject a single extreme spike so auditor flags a risk signal (not fraud).
                views *= 30.0
            likes = views * 0.04
            comments = views * 0.004
            caption = (
                "Sunscreen SPF 50 skincare routine for college students"
                if cat == "skincare"
                else "Smartphone benchmark unboxing review"
            )
            rows.append(
                {
                    "creator_id": f"CR_{c_idx:03d}",
                    "platform": "youtube",
                    "post_id": f"v_{c_idx}_{p_idx}",
                    "post_date": ts,
                    "follower_count": float(40_000 * c_idx),
                    "content_category": cat,
                    "content_format": "video",
                    "caption": caption,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "shares": np.nan,
                    "engagement_rate": (likes + comments) / views,
                }
            )
    return pd.DataFrame(rows)


def test_trend_scout_detects_growing_category() -> None:
    df = _make_agent_fixture()
    reports = TrendScoutAgent().analyze(df)
    assert set(reports.keys()) == {"skincare", "tech_gadgets"}
    assert reports["skincare"].trend_score > reports["tech_gadgets"].trend_score
    assert reports["skincare"].momentum_label == "growing"


def test_campaign_auditor_flags_relevance_and_non_defamatory_wording() -> None:
    df = _make_agent_fixture()
    audits = CampaignAuditorAgent().audit(
        df,
        brief_text="sunscreen skincare college students",
        preferred_categories=["skincare"],
    )
    assert audits["CR_001"].brand_relevance_score > audits["CR_005"].brand_relevance_score
    assert any("spike" in f.lower() for f in audits["CR_003"].risk_flags)
    # Never accuse creators of fraud.
    for report in audits.values():
        assert "not proof of fraud" in report.explanation.lower() or "consistent" in report.explanation.lower()


def test_conflict_resolver_penalises_disagreement_and_applies_exclusions() -> None:
    trends = {
        "skincare": TrendReport("skincare", 85.0, "growing", 20.0, 25.0, 0.04, 25000.0, "holt", 12, 10, "high", "ok", "none"),
    }
    preds = {
        "CR_001": CreatorPrediction("CR_001", "skincare", "video", 50000, 30000, 15000, 50000, 1800, 900, 3000, 25000, 1500, 20.0, 20.0, 1.1, 30, "high", "v1", "rf", "ok"),
        "CR_002": CreatorPrediction("CR_002", "skincare", "video", 50000, 40000, 15000, 80000, 2200, 900, 4000, 25000, 1500, 60.0, 46.0, 1.6, 30, "high", "v1", "rf", "ok"),
    }
    audits = {
        "CR_001": AuditReport("CR_001", "skincare", 15.0, 15.0, 90.0, "sufficient", 30, 0.05, 0.4, [], "clean"),
        "CR_002": AuditReport("CR_002", "skincare", 75.0, 80.0, 90.0, "sufficient", 30, 0.05, 2.5, ["high variance"], "signals"),
    }
    prices = pd.DataFrame(
        [
            {"creator_id": "CR_001", "estimated_price_inr": 50000, "price_source": "SIMULATED"},
            {"creator_id": "CR_002", "estimated_price_inr": 50000, "price_source": "SIMULATED"},
        ]
    )

    resolver = ConflictResolverEngine()
    scored = resolver.resolve(trends, preds, audits, prices, objective="engagement", risk_tolerance="low")
    by_id = {c.creator_id: c for c in scored}

    assert by_id["CR_001"].eligible is True
    assert by_id["CR_002"].eligible is False  # Risk 75 > low tolerance cap 40
    assert by_id["CR_002"].agent_conflict is True
    assert by_id["CR_001"].composite_score > by_id["CR_002"].composite_score
    assert by_id["CR_002"].recommendation_confidence != "high"
    assert by_id["CR_001"].verdict == "RECOMMENDED"
    assert by_id["CR_002"].verdict == "NOT RECOMMENDED"
    assert by_id["CR_001"].cost_per_1k_expected_views > 0
    assert by_id["CR_001"].conservative_views_p10 == by_id["CR_001"].views_low_80
    assert by_id["CR_001"].engagement_quality_pct > 0
