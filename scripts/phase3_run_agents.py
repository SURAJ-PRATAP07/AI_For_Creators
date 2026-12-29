"""PHASE 3 — Run all three specialist agents + Conflict Resolution Engine.

Runs Trend Scout, Influencer Intel (loaded trained model), Campaign Auditor, and
the Conflict Resolver on the sample sunscreen campaign brief, printing a concise
diagnostic table and writing `data/processed/agent_analysis_sample.json`.

Usage:
    python scripts/phase3_run_agents.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.campaign_auditor import CampaignAuditorAgent  # noqa: E402
from agents.conflict_resolver import ConflictResolverEngine  # noqa: E402
from agents.influencer_intel import InfluencerIntelAgent  # noqa: E402
from agents.trend_scout import TrendScoutAgent  # noqa: E402
from utils.config import (  # noqa: E402
    FEATURES_PARQUET,
    PROCESSED_DATA_DIR,
    SIMULATED_PRICES_CSV,
    UNIFIED_POSTS_PARQUET,
)

SAMPLE_BRIEF = (
    "We are launching a sunscreen brand targeting college students aged 18-25 in India. "
    "Our primary objective is maximum engagement. We prefer authentic creators who make "
    "skincare, lifestyle and college-related content."
)
SAMPLE_CATEGORIES = ["skincare", "beauty", "college_lifestyle", "lifestyle"]


def main() -> None:
    unified_df = pd.read_parquet(UNIFIED_POSTS_PARQUET)
    features_df = pd.read_parquet(FEATURES_PARQUET)
    prices_df = pd.read_csv(SIMULATED_PRICES_CSV)

    trend_agent = TrendScoutAgent()
    intel_agent = InfluencerIntelAgent()
    auditor_agent = CampaignAuditorAgent()
    resolver = ConflictResolverEngine()

    trend_reports = trend_agent.analyze(unified_df)
    intel_preds = intel_agent.predict_creators(features_df)
    audit_reports = auditor_agent.audit(
        unified_df,
        brief_text=SAMPLE_BRIEF,
        preferred_categories=SAMPLE_CATEGORIES,
    )
    scored = resolver.resolve(
        trend_reports=trend_reports,
        intel_predictions=intel_preds,
        audit_reports=audit_reports,
        prices_df=prices_df,
        objective="engagement",
        risk_tolerance="medium",
    )

    print("=== AGENT 1: TREND SCOUT ===")
    for report in sorted(trend_reports.values(), key=lambda r: r.trend_score, reverse=True):
        print(
            f"  {report.content_category:<18} score={report.trend_score:5.1f}  "
            f"momentum={report.momentum_label:<9} conf={report.confidence:<6} "
            f"eng_Δ={report.engagement_growth_pct:+6.1f}% views_Δ={report.views_growth_pct:+6.1f}%"
        )

    conflicts = [c for c in scored if c.agent_conflict]
    eligible = [c for c in scored if c.eligible]
    print(f"\n=== CONFLICT RESOLUTION SUMMARY ===")
    print(f"  Total creators: {len(scored)} | Eligible: {len(eligible)} | Conflicts flagged: {len(conflicts)}")
    print("\nTop 10 Eligible Creators:")
    for c in eligible[:10]:
        flag = " [CONFLICT]" if c.agent_conflict else ""
        print(
            f"  {c.creator_id} | cat={c.content_category:<17} | score={c.composite_score:5.1f} | "
            f"pred_eng={c.predicted_engagement:7,.0f} | rel={c.brand_relevance_score:4.1f} | "
            f"risk={c.audit_risk_score:4.1f} | conf={c.recommendation_confidence:<6} | "
            f"fee=₹{c.estimated_price_inr:>7,} ({c.price_source}){flag}"
        )

    if conflicts:
        print("\nSample Agent Disagreement:")
        for c in conflicts[:3]:
            print(f"  {c.creator_id}: {c.conflict_reason}")

    out_path = PROCESSED_DATA_DIR / "agent_analysis_sample.json"
    out_path.write_text(
        json.dumps(
            {
                "sample_brief": SAMPLE_BRIEF,
                "trends": {k: v.to_dict() for k, v in trend_reports.items()},
                "scored_creators": [c.to_dict() for c in scored],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Phase 3 DONE] Saved full multi-agent analysis to {out_path}")


if __name__ == "__main__":
    main()
