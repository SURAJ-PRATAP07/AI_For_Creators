"""PHASE 4 — Step 2: Mandatory Test 4 — Historical Campaign Allocation Backtest.

Compares under the EXACT SAME budget and EXACT SAME `SIMULATED` creator fees:
1. **SPEND IT RIGHT** (Trend Scout + Influencer Intel + Campaign Auditor + MILP Optimiser)
   planned using STRICTLY pre-test historical data (`post_date < test_cutoff`).
2. **Naive Baseline: Most-Followed Creators** (greedy allocation by subscriber count).

Evaluates both portfolios on REAL, UNSEEN chronological test-period posts
(`post_date >= test_cutoff`, never seen during planning!).

Usage:
    python scripts/phase4_backtest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.campaign_auditor import CampaignAuditorAgent  # noqa: E402
from agents.conflict_resolver import ConflictResolverEngine  # noqa: E402
from agents.influencer_intel import InfluencerIntelAgent  # noqa: E402
from agents.trend_scout import TrendScoutAgent  # noqa: E402
from ml.feature_engineering import split_chronological  # noqa: E402
from ml.preprocessing import generate_simulated_creator_prices  # noqa: E402
from optimisation.budget_optimizer import optimise_campaign_budget  # noqa: E402
from optimisation.constraints import OptimisationConfig  # noqa: E402
from utils.config import (  # noqa: E402
    FEATURES_PARQUET,
    MODELS_DIR,
    UNIFIED_POSTS_PARQUET,
)


def _evaluate_portfolio(
    creator_ids: list[str],
    fee_lookup: dict[str, int],
    realised_lookup: dict[str, dict[str, float]],
    predicted_lookup: dict[str, dict[str, float]] | None = None,
    budget_inr: float = 1_000_000.0,
) -> dict[str, Any]:
    total_spend = sum(fee_lookup[cid] for cid in creator_ids)
    real_views = sum(realised_lookup[cid]["avg_views"] for cid in creator_ids)
    real_eng = sum(realised_lookup[cid]["avg_engagement"] for cid in creator_ids)

    pred_views = (
        sum(predicted_lookup[cid]["pred_views"] for cid in creator_ids) if predicted_lookup else None
    )
    pred_eng = (
        sum(predicted_lookup[cid]["pred_eng"] for cid in creator_ids) if predicted_lookup else None
    )

    spend_lakhs = max(total_spend / 100_000.0, 0.01)
    return {
        "creator_count": len(creator_ids),
        "creators": creator_ids,
        "total_spend_inr": int(total_spend),
        "budget_utilisation_pct": round(total_spend / budget_inr * 100.0, 2),
        "realised_views_sum_of_avg_post": round(real_views, 1),
        "realised_engagement_sum_of_avg_post": round(real_eng, 1),
        "realised_views_per_lakh_inr": round(real_views / spend_lakhs, 1),
        "realised_engagement_per_lakh_inr": round(real_eng / spend_lakhs, 1),
        "predicted_views": round(pred_views, 1) if pred_views is not None else None,
        "predicted_engagement": round(pred_eng, 1) if pred_eng is not None else None,
    }


def run_backtest(budget_inr: float = 1_000_000.0) -> dict[str, Any]:
    unified_df = pd.read_parquet(UNIFIED_POSTS_PARQUET)
    features_df = pd.read_parquet(FEATURES_PARQUET)
    unified_df["post_date"] = pd.to_datetime(unified_df["post_date"], utc=True)
    features_df["post_date"] = pd.to_datetime(features_df["post_date"], utc=True)

    _, _, test_df, split_info = split_chronological(features_df, require_prior_post=True)
    test_cutoff = test_df["post_date"].min()
    test_end = test_df["post_date"].max()

    # Realised performance during the strictly unseen chronological test window.
    test_raw = unified_df[unified_df["post_date"] >= test_cutoff].copy()
    test_raw["engagement"] = test_raw["likes"].fillna(0) + test_raw["comments"].fillna(0)

    realised_lookup: dict[str, dict[str, float]] = {}
    for cid, grp in test_raw.groupby("creator_id"):
        realised_lookup[str(cid)] = {
            "avg_views": float(grp["views"].mean()),
            "avg_engagement": float(grp["engagement"].mean()),
            "test_posts": int(len(grp)),
        }
    active_test_creators = set(realised_lookup.keys())

    # Pre-test simulated prices (strictly NO leakage from test posts!).
    pre_test_prices = generate_simulated_creator_prices(unified_df, cutoff_date=test_cutoff)
    pre_test_prices = pre_test_prices[
        pre_test_prices["creator_id"].isin(active_test_creators)
    ].reset_index(drop=True)
    fee_lookup = {
        str(r["creator_id"]): int(r["estimated_price_inr"]) for _, r in pre_test_prices.iterrows()
    }

    # Run all 3 agents strictly on pre-cutoff data (`as_of_date=test_cutoff`).
    brief = (
        "Launch campaign targeting Indian youth across beauty, skincare, lifestyle and tech. "
        "Primary objective: maximum engagement per rupee spent."
    )
    trends = TrendScoutAgent().analyze(unified_df, as_of_date=test_cutoff)
    preds = InfluencerIntelAgent().predict_creators(features_df, as_of_date=test_cutoff)
    audits = CampaignAuditorAgent().audit(unified_df, brief_text=brief, preferred_categories=[], as_of_date=test_cutoff)

    # Filter to creators who actually posted in the test window so realised outcomes are real.
    preds_active = {k: v for k, v in preds.items() if k in active_test_creators}
    audits_active = {k: v for k, v in audits.items() if k in active_test_creators}

    scored = ConflictResolverEngine().resolve(
        trend_reports=trends,
        intel_predictions=preds_active,
        audit_reports=audits_active,
        prices_df=pre_test_prices,
        objective="engagement",
        risk_tolerance="medium",
    )

    # 1 post per creator for clean apples-to-apples comparison on realised average test-period post.
    sir_plan = optimise_campaign_budget(
        scored,
        OptimisationConfig(
            budget_inr=budget_inr,
            objective="engagement",
            max_posts_per_creator=1,
            max_budget_share_per_creator=0.35,
            min_distinct_creators=3,
            max_category_spend_share=None,
            use_multi_agent_modifier=True,
        ),
    )
    sir_ids = [item.creator_id for item in sir_plan.selected_creators]
    pred_lookup = {
        item.creator_id: {
            "pred_views": item.predicted_views,
            "pred_eng": item.predicted_engagement,
        }
        for item in sir_plan.selected_creators
    }
    sir_result = _evaluate_portfolio(sir_ids, fee_lookup, realised_lookup, pred_lookup, budget_inr)

    # Naive Baseline: Most-Followed Creators under EXACT SAME budget & fees (1 post each).
    followers_sorted = pre_test_prices.sort_values("follower_count_snapshot", ascending=False)
    naive_ids: list[str] = []
    spent = 0
    for _, row in followers_sorted.iterrows():
        cid = str(row["creator_id"])
        fee = int(row["estimated_price_inr"])
        if spent + fee <= budget_inr:
            naive_ids.append(cid)
            spent += fee
    naive_result = _evaluate_portfolio(naive_ids, fee_lookup, realised_lookup, None, budget_inr)

    eng_lift_pct = (
        (sir_result["realised_engagement_sum_of_avg_post"] - naive_result["realised_engagement_sum_of_avg_post"])
        / max(naive_result["realised_engagement_sum_of_avg_post"], 1e-9)
        * 100.0
    )
    eng_eff_lift_pct = (
        (sir_result["realised_engagement_per_lakh_inr"] - naive_result["realised_engagement_per_lakh_inr"])
        / max(naive_result["realised_engagement_per_lakh_inr"], 1e-9)
        * 100.0
    )
    views_lift_pct = (
        (sir_result["realised_views_sum_of_avg_post"] - naive_result["realised_views_sum_of_avg_post"])
        / max(naive_result["realised_views_sum_of_avg_post"], 1e-9)
        * 100.0
    )

    report = {
        "test_window": f"{test_cutoff.isoformat()} -> {test_end.isoformat()}",
        "active_creators_with_test_posts": len(active_test_creators),
        "budget_inr": budget_inr,
        "price_source": "SIMULATED (computed strictly from pre-test posts)",
        "objective": "engagement",
        "spend_it_right": sir_result,
        "most_followed_baseline": naive_result,
        "comparison": {
            "realised_engagement_lift_pct": round(float(eng_lift_pct), 2),
            "realised_engagement_per_lakh_lift_pct": round(float(eng_eff_lift_pct), 2),
            "realised_views_lift_pct": round(float(views_lift_pct), 2),
        },
        "creator_level_breakdown": {
            "spend_it_right": [
                {
                    "creator_id": cid,
                    "fee_inr": fee_lookup[cid],
                    "pred_eng": round(pred_lookup[cid]["pred_eng"], 1),
                    "realised_avg_eng": round(realised_lookup[cid]["avg_engagement"], 1),
                    "realised_avg_views": round(realised_lookup[cid]["avg_views"], 1),
                    "test_posts": realised_lookup[cid]["test_posts"],
                }
                for cid in sir_ids
            ],
            "most_followed_baseline": [
                {
                    "creator_id": cid,
                    "fee_inr": fee_lookup[cid],
                    "realised_avg_eng": round(realised_lookup[cid]["avg_engagement"], 1),
                    "realised_avg_views": round(realised_lookup[cid]["avg_views"], 1),
                    "test_posts": realised_lookup[cid]["test_posts"],
                }
                for cid in naive_ids
            ],
        },
        "note": (
            "Each selected creator receives 1 sponsored slot, evaluated against their actual "
            "mean post performance across the unseen chronological test window. "
            "All prices are explicitly SIMULATED from pre-test history only."
        ),
    }

    out_path = MODELS_DIR / "backtest_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TEST 4: HISTORICAL CAMPAIGN ALLOCATION BACKTEST ===")
    print(f"Unseen test window: {report['test_window']} | Budget: ₹{budget_inr:,.0f} | Active creators: {len(active_test_creators)}")
    print(f"\n  SPEND IT RIGHT ({sir_result['creator_count']} creators, ₹{sir_result['total_spend_inr']:,} = {sir_result['budget_utilisation_pct']:.1f}%):")
    print(f"    Predicted Engagement : {sir_result['predicted_engagement']:,.0f}")
    print(f"    Realised Engagement  : {sir_result['realised_engagement_sum_of_avg_post']:,.0f}  ({sir_result['realised_engagement_per_lakh_inr']:,.0f} / ₹1L)")
    print(f"    Realised Views       : {sir_result['realised_views_sum_of_avg_post']:,.0f}  ({sir_result['realised_views_per_lakh_inr']:,.0f} / ₹1L)")
    print(f"\n  MOST-FOLLOWED BASELINE ({naive_result['creator_count']} creators, ₹{naive_result['total_spend_inr']:,} = {naive_result['budget_utilisation_pct']:.1f}%):")
    print(f"    Realised Engagement  : {naive_result['realised_engagement_sum_of_avg_post']:,.0f}  ({naive_result['realised_engagement_per_lakh_inr']:,.0f} / ₹1L)")
    print(f"    Realised Views       : {naive_result['realised_views_sum_of_avg_post']:,.0f}  ({naive_result['realised_views_per_lakh_inr']:,.0f} / ₹1L)")
    print(f"\n  LIFT (SPEND IT RIGHT vs. MOST-FOLLOWED):")
    print(f"    Realised Engagement  : {eng_lift_pct:+.1f}%  (per ₹1L: {eng_eff_lift_pct:+.1f}%)")
    print(f"    Realised Views       : {views_lift_pct:+.1f}%")
    print(f"\nSaved backtest report to {out_path}")
    return report


def main() -> None:
    run_backtest(budget_inr=1_000_000.0)


if __name__ == "__main__":
    main()
