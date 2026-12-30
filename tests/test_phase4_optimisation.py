"""Automated Phase 4 tests: MILP budget constraints, dynamic replanning, and exclusions."""

from __future__ import annotations

from agents.conflict_resolver import ScoredCreator
from optimisation.budget_optimizer import optimise_campaign_budget
from optimisation.constraints import OptimisationConfig


def _sample_creators() -> list[ScoredCreator]:
    data = [
        ("CR_001", "skincare", 150_000, 120_000, 6_000, 72.0, 80.0, 85.0, 15.0, 80.0, True),
        ("CR_002", "beauty",   100_000,  85_000, 4_800, 76.0, 78.0, 82.0, 18.0, 78.0, True),
        ("CR_003", "lifestyle", 80_000,  60_000, 3_200, 58.0, 60.0, 70.0, 22.0, 64.0, True),
        ("CR_004", "skincare",  60_000,  40_000, 2_800, 68.0, 75.0, 80.0, 12.0, 74.0, True),
        ("CR_005", "fitness",  250_000, 350_000, 5_100, 35.0, 40.0, 35.0, 35.0, 42.0, True),
        ("CR_006", "tech",     120_000, 150_000, 7_000, 85.0, 90.0, 20.0, 82.0, 30.0, False),
    ]
    out: list[ScoredCreator] = []
    for cid, cat, fee, pv, pe, trend, rel, _unused, risk, comp, elig in data:
        out.append(
            ScoredCreator(
                creator_id=cid,
                content_category=cat,
                dominant_format="video",
                follower_count_snapshot=100_000,
                estimated_price_inr=fee,
                price_source="SIMULATED",
                trend_score=trend,
                momentum_label="growing" if trend >= 60 else "stable",
                trend_confidence="high",
                predicted_views=pv,
                views_low_80=pv * 0.5,
                views_high_80=pv * 1.8,
                predicted_engagement=pe,
                eng_low_80=pe * 0.5,
                eng_high_80=pe * 1.8,
                delta_views_vs_avg_pct=5.0,
                delta_eng_vs_avg_pct=5.0,
                intel_confidence="high",
                relative_uncertainty=1.2,
                value_per_lakh_inr=pe / (fee / 100_000),
                audit_risk_score=risk,
                brand_relevance_score=rel,
                data_sufficiency="sufficient",
                risk_flags=[],
                composite_score=comp,
                recommendation_confidence="high",
                agent_conflict=not elig,
                conflict_reason="high risk" if not elig else "aligned",
                eligible=elig,
                ineligibility_reason="Risk cap" if not elig else "",
                rationale="test",
            )
        )
    return out


def test_budget_cap_and_ineligible_excluded() -> None:
    creators = _sample_creators()
    plan = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=600_000, objective="engagement"))
    assert plan.solver_status == "Optimal"
    assert plan.total_spend_inr <= 600_000
    selected_ids = {i.creator_id for i in plan.selected_creators}
    assert "CR_006" not in selected_ids
    for item in plan.selected_creators:
        assert item.total_spend_inr <= 0.35 * 600_000


def test_dynamic_budget_reduction_and_objective_switch() -> None:
    creators = _sample_creators()
    plan_10l = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=1_000_000, objective="engagement"))
    plan_4l = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=400_000, objective="engagement"))
    assert plan_4l.total_spend_inr <= 400_000
    assert plan_4l.total_spend_inr < plan_10l.total_spend_inr
    assert plan_4l.totals["total_sponsored_posts"] != plan_10l.totals["total_sponsored_posts"]

    plan_views = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=1_000_000, objective="views"))
    assert plan_views.totals["predicted_views"] >= plan_10l.totals["predicted_views"]


def test_exclusion_and_infeasibility_handling() -> None:
    creators = _sample_creators()
    plan_base = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=600_000, objective="engagement"))
    top_id = plan_base.selected_creators[0].creator_id

    for c in creators:
        if c.creator_id == top_id:
            c.eligible = False
            c.ineligibility_reason = "Excluded by manager"

    plan_excl = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=600_000, objective="engagement"))
    assert top_id not in {i.creator_id for i in plan_excl.selected_creators}

    # Tiny budget below cheapest creator fee * cap returns clean Infeasible status (no crash).
    plan_tiny = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=10_000, objective="engagement"))
    assert plan_tiny.solver_status == "Infeasible"
    assert len(plan_tiny.diagnostics) > 0


def test_rss_intervals_risk_adjustment_and_sponsored_factor() -> None:
    creators = _sample_creators()
    plan_base = optimise_campaign_budget(creators, OptimisationConfig(budget_inr=600_000, objective="engagement"))
    plan_spons = optimise_campaign_budget(
        creators,
        OptimisationConfig(budget_inr=600_000, objective="engagement", sponsored_adjustment=0.80),
    )
    # RSS campaign interval under independence should be no wider than worst-case additive sum.
    assert plan_base.totals["rss_eng_low_80"] >= plan_base.totals["eng_low_80"]
    assert plan_base.totals["rss_eng_high_80"] <= plan_base.totals["eng_high_80"]
    # Sponsored adjustment scales predicted totals deterministically when selection stays same.
    assert plan_spons.totals["predicted_engagement"] <= plan_base.totals["predicted_engagement"] * 0.85

    # Risk-aversion lambda runs cleanly and produces valid Optimal plan.
    plan_safe = optimise_campaign_budget(
        creators,
        OptimisationConfig(budget_inr=600_000, objective="engagement", risk_aversion_lambda=0.6),
    )
    assert plan_safe.solver_status == "Optimal"
