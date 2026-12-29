"""PHASE 4 — Step 1: Run dynamic MILP budget optimisation across 4 manager scenarios.

Proves the optimiser genuinely re-solves (never proportionally scales) when:
1. Base plan: ₹10,00,000, engagement objective, medium risk tolerance.
2. Reduced budget: ₹6,00,000, engagement objective, medium risk tolerance.
3. Objective switch: ₹10,00,000, views objective, medium risk tolerance.
4. Tighter risk + exclusion: ₹10,00,000, low risk tolerance, excluding #1 pick from base.

Usage:
    python scripts/phase4_run_optimisation.py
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
from optimisation.budget_optimizer import optimise_campaign_budget  # noqa: E402
from optimisation.constraints import OptimisationConfig  # noqa: E402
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


def _print_plan(label: str, plan) -> None:
    print(f"\n=== {label} ===")
    print(
        f"Status: {plan.solver_status} | Budget: ₹{plan.budget_inr:,.0f} | "
        f"Spend: ₹{plan.total_spend_inr:,} ({plan.budget_utilisation_pct:.1f}%) | "
        f"Creators: {int(plan.totals['creator_count'])} | Posts: {int(plan.totals['total_sponsored_posts'])}"
    )
    print(
        f"Predicted Engagement: {plan.totals['predicted_engagement']:,.0f} "
        f"[80%: {plan.totals['eng_low_80']:,.0f}–{plan.totals['eng_high_80']:,.0f}] | "
        f"Predicted Views: {plan.totals['predicted_views']:,.0f}"
    )
    for item in plan.selected_creators:
        cflag = " [CONFLICT]" if item.agent_conflict else ""
        print(
            f"  - {item.creator_id} ({item.content_category:<17}) | {item.sponsored_posts} post(s) | "
            f"₹{item.total_spend_inr:>7,} ({item.price_source}) | eng={item.predicted_engagement:>7,.0f} | "
            f"risk={item.audit_risk_score:4.1f} | rel={item.brand_relevance_score:4.1f}{cflag}"
        )


def main() -> None:
    unified_df = pd.read_parquet(UNIFIED_POSTS_PARQUET)
    features_df = pd.read_parquet(FEATURES_PARQUET)
    prices_df = pd.read_csv(SIMULATED_PRICES_CSV)

    trends = TrendScoutAgent().analyze(unified_df)
    preds = InfluencerIntelAgent().predict_creators(features_df)
    audits = CampaignAuditorAgent().audit(unified_df, SAMPLE_BRIEF, SAMPLE_CATEGORIES)
    resolver = ConflictResolverEngine()

    # Scenario 1: ₹10L Engagement
    scored_eng = resolver.resolve(trends, preds, audits, prices_df, objective="engagement", risk_tolerance="medium")
    plan_10l = optimise_campaign_budget(scored_eng, OptimisationConfig(budget_inr=1_000_000, objective="engagement"))
    _print_plan("SCENARIO 1: ₹10,00,000 | Engagement | Medium Risk", plan_10l)

    # Scenario 2: ₹6L Engagement (reduced budget re-optimisation)
    plan_6l = optimise_campaign_budget(scored_eng, OptimisationConfig(budget_inr=600_000, objective="engagement"))
    _print_plan("SCENARIO 2: ₹6,00,000 | Engagement | Medium Risk", plan_6l)

    # Scenario 3: ₹10L Views objective
    scored_views = resolver.resolve(trends, preds, audits, prices_df, objective="views", risk_tolerance="medium")
    plan_views = optimise_campaign_budget(scored_views, OptimisationConfig(budget_inr=1_000_000, objective="views"))
    _print_plan("SCENARIO 3: ₹10,00,000 | Views | Medium Risk", plan_views)

    # Scenario 4: Low risk + exclude top pick from Scenario 1
    top_pick = plan_10l.selected_creators[0].creator_id if plan_10l.selected_creators else ""
    scored_low = resolver.resolve(
        trends, preds, audits, prices_df, objective="engagement", risk_tolerance="low",
        excluded_creators=[top_pick] if top_pick else [],
    )
    plan_low = optimise_campaign_budget(
        scored_low, OptimisationConfig(budget_inr=1_000_000, objective="engagement", risk_tolerance="low")
    )
    _print_plan(f"SCENARIO 4: ₹10,00,000 | Low Risk + Exclude {top_pick}", plan_low)

    out_path = PROCESSED_DATA_DIR / "optimisation_scenarios.json"
    out_path.write_text(
        json.dumps(
            {
                "scenario_1_10l_engagement": plan_10l.to_dict(),
                "scenario_2_6l_engagement": plan_6l.to_dict(),
                "scenario_3_10l_views": plan_views.to_dict(),
                "scenario_4_10l_low_risk_excl": plan_low.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Phase 4 DONE] Saved scenario outputs to {out_path}")


if __name__ == "__main__":
    main()
