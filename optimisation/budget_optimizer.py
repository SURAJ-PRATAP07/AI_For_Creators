"""MILP Budget Optimisation Engine (`optimisation/budget_optimizer.py`).

Uses PuLP (open-source CBC solver) to allocate a campaign budget across
eligible creators scored by Trend Scout, Influencer Intel, and Campaign Auditor.

Formulation (Binary Slot Expansion for exact diminishing returns):
    z[i, k] in {0, 1}   -> 1 if creator i receives their k-th sponsored post (k = 1..M)
    z[i, k] <= z[i, k-1]  (ordering constraint)
    y[i] = z[i, 1]        (1 if creator i is selected at all)

Objective:
    maximise sum_{i, k} z[i, k] * base_metric[i] * modifier[i] * (decay ** (k - 1))

Constraints:
    1. Total spend <= budget_inr
    2. Creator spend <= max_budget_share_per_creator * budget_inr
    3. Min distinct creators >= min_distinct_creators (auto-checked for feasibility)
    4. Optional category spend cap <= max_category_spend_share * budget_inr
    5. Only `eligible == True` creators enter the decision variables
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import pulp

from agents.conflict_resolver import ScoredCreator
from optimisation.constraints import OptimisationConfig


@dataclass
class AllocationItem:
    """Single creator allocation inside an optimised `CampaignPlan`."""

    creator_id: str
    content_category: str
    dominant_format: str
    sponsored_posts: int
    unit_price_inr: int
    total_spend_inr: int
    price_source: str
    predicted_views: float
    views_low_80: float
    views_high_80: float
    predicted_engagement: float
    eng_low_80: float
    eng_high_80: float
    trend_score: float
    momentum_label: str
    brand_relevance_score: float
    audit_risk_score: float
    composite_score: float
    recommendation_confidence: str
    agent_conflict: bool
    conflict_reason: str
    selection_rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignPlan:
    """Complete JSON-serialisable output of the Budget Optimisation Engine."""

    plan_id: str
    solver_status: str                 # "Optimal" | "Infeasible" | "NoEligibleCreators"
    budget_inr: float
    total_spend_inr: int
    remaining_budget_inr: float
    budget_utilisation_pct: float
    objective: str
    selected_creators: list[AllocationItem]
    totals: dict[str, float]
    excluded_summary: dict[str, Any]
    constraints_used: dict[str, Any]
    diagnostics: list[str]
    price_disclaimer: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["selected_creators"] = [item.to_dict() for item in self.selected_creators]
        return data


def _effective_slot_value(creator: ScoredCreator, config: OptimisationConfig, slot_idx: int) -> float:
    """Compute objective value for creator's `slot_idx`-th post (0-indexed).

    Supports optional risk-adjusted scoring via `risk_aversion_lambda` (penalises
    wide downside uncertainty `predicted - low_80`) and optional transparent
    `sponsored_adjustment` factor.
    """
    if config.objective == "engagement":
        base = creator.predicted_engagement
        downside = max(creator.predicted_engagement - creator.eng_low_80, 0.0)
    else:
        base = creator.predicted_views
        downside = max(creator.predicted_views - creator.views_low_80, 0.0)

    risk_adjusted_base = max(base - config.risk_aversion_lambda * downside, 0.0) * config.sponsored_adjustment
    if config.use_multi_agent_modifier:
        # Keeps predicted metric central while letting Trend Scout + Campaign Auditor steer choices.
        modifier = 0.50 + 0.50 * (creator.composite_score / 100.0)
    else:
        modifier = 1.0
    decay = config.repeat_post_decay ** slot_idx
    return float(max(risk_adjusted_base, 0.0) * modifier * decay)


def optimise_campaign_budget(
    scored_creators: list[ScoredCreator],
    config: OptimisationConfig,
) -> CampaignPlan:
    """Solve the MILP budget allocation problem and return a `CampaignPlan`."""
    config.validate()
    plan_id = f"plan-{uuid4().hex[:8]}"
    created_at = datetime.now(timezone.utc).isoformat()
    disclaimer = (
        "All creator sponsorship fees (`SIMULATED`) are benchmark estimates in INR, "
        "not live creator quotes. Individual intervals represent 80% split-conformal bounds "
        "on organic historical uploads; campaign-level `rss_*` intervals combine creator "
        "variances under independence (`sqrt(sum sigma_i^2)`), while additive bounds assume "
        "worst-case perfect correlation (+1)."
    )
    if config.sponsored_adjustment != 1.0:
        disclaimer += f" Applied user-selected sponsored adjustment factor: {config.sponsored_adjustment:.2f}×."

    eligible = [c for c in scored_creators if c.eligible and c.estimated_price_inr > 0]
    ineligible = [c for c in scored_creators if not c.eligible]

    excluded_reasons: dict[str, int] = {}
    for c in ineligible:
        key = c.ineligibility_reason.split(";")[0].strip() or "Ineligible"
        excluded_reasons[key] = excluded_reasons.get(key, 0) + 1

    excluded_summary = {
        "total_candidates": len(scored_creators),
        "eligible_count": len(eligible),
        "excluded_count": len(ineligible),
        "top_reasons": excluded_reasons,
    }

    if not eligible:
        return CampaignPlan(
            plan_id=plan_id,
            solver_status="NoEligibleCreators",
            budget_inr=config.budget_inr,
            total_spend_inr=0,
            remaining_budget_inr=config.budget_inr,
            budget_utilisation_pct=0.0,
            objective=config.objective,
            selected_creators=[],
            totals={
                "creator_count": 0,
                "total_sponsored_posts": 0,
                "predicted_views": 0.0,
                "views_low_80": 0.0,
                "views_high_80": 0.0,
                "predicted_engagement": 0.0,
                "eng_low_80": 0.0,
                "eng_high_80": 0.0,
            },
            excluded_summary=excluded_summary,
            constraints_used=config.to_dict(),
            diagnostics=[
                "No creators satisfied eligibility constraints. Try raising risk tolerance, "
                "lowering minimum relevance, or removing exclusions."
            ],
            price_disclaimer=disclaimer,
            created_at_utc=created_at,
        )

    diagnostics: list[str] = []
    max_slots = int(config.max_posts_per_creator)
    budget = float(config.budget_inr)
    creator_cap_inr = config.max_budget_share_per_creator * budget

    # Check whether per-creator cap allows at least 1 post for affordable creators.
    feasible_by_cap = [c for c in eligible if c.estimated_price_inr <= creator_cap_inr]
    if not feasible_by_cap:
        return CampaignPlan(
            plan_id=plan_id,
            solver_status="Infeasible",
            budget_inr=budget,
            total_spend_inr=0,
            remaining_budget_inr=budget,
            budget_utilisation_pct=0.0,
            objective=config.objective,
            selected_creators=[],
            totals={
                "creator_count": 0,
                "total_sponsored_posts": 0,
                "predicted_views": 0.0,
                "views_low_80": 0.0,
                "views_high_80": 0.0,
                "predicted_engagement": 0.0,
                "eng_low_80": 0.0,
                "eng_high_80": 0.0,
            },
            excluded_summary=excluded_summary,
            constraints_used=config.to_dict(),
            diagnostics=[
                f"Budget ₹{budget:,.0f} with per-creator cap {config.max_budget_share_per_creator*100:.0f}% "
                f"(₹{creator_cap_inr:,.0f}) is below the cheapest eligible creator fee "
                f"(₹{min(c.estimated_price_inr for c in eligible):,.0f}). Increase budget or relax per-creator cap."
            ],
            price_disclaimer=disclaimer,
            created_at_utc=created_at,
        )

    # Check minimum distinct creators feasibility against budget.
    cheapest_fees = sorted(c.estimated_price_inr for c in feasible_by_cap)
    effective_min_creators = int(config.min_distinct_creators)
    if sum(cheapest_fees[:effective_min_creators]) > budget:
        max_possible = 0
        running = 0.0
        for fee in cheapest_fees:
            if running + fee <= budget:
                running += fee
                max_possible += 1
        diagnostics.append(
            f"Budget ₹{budget:,.0f} cannot afford {effective_min_creators} distinct creators "
            f"(max possible under cap: {max_possible}); diversity floor relaxed to {max_possible}."
        )
        effective_min_creators = max_possible

    prob = pulp.LpProblem("SpendItRight_Budget_Optimisation", pulp.LpMaximize)

    # Binary slot variables z[(cid, k)] for k in 0..max_slots-1.
    z: dict[tuple[str, int], pulp.LpVariable] = {}
    for c in feasible_by_cap:
        for k in range(max_slots):
            z[(c.creator_id, k)] = pulp.LpVariable(f"z_{c.creator_id}_{k}", cat="Binary")
        # Ordering constraint: slot k can be chosen only if slot k-1 is chosen.
        for k in range(1, max_slots):
            prob += (
                z[(c.creator_id, k)] <= z[(c.creator_id, k - 1)],
                f"order_{c.creator_id}_{k}",
            )

    # Objective: maximise multi-agent adjusted predicted outcome with diminishing returns.
    prob += (
        pulp.lpSum(
            z[(c.creator_id, k)] * _effective_slot_value(c, config, k)
            for c in feasible_by_cap
            for k in range(max_slots)
        ),
        "Total_Objective_Value",
    )

    # Constraint 1: Total spend <= budget.
    prob += (
        pulp.lpSum(
            z[(c.creator_id, k)] * c.estimated_price_inr
            for c in feasible_by_cap
            for k in range(max_slots)
        )
        <= budget,
        "Total_Budget_Cap",
    )

    # Constraint 2: Per-creator spend <= max_budget_share_per_creator * budget.
    for c in feasible_by_cap:
        prob += (
            pulp.lpSum(z[(c.creator_id, k)] * c.estimated_price_inr for k in range(max_slots))
            <= creator_cap_inr,
            f"Creator_Cap_{c.creator_id}",
        )

    # Constraint 3: Minimum distinct creators.
    if effective_min_creators > 0:
        prob += (
            pulp.lpSum(z[(c.creator_id, 0)] for c in feasible_by_cap) >= effective_min_creators,
            "Min_Distinct_Creators",
        )

    # Constraint 4: Category concentration cap (only applied if >= 2 categories available).
    categories = sorted({c.content_category for c in feasible_by_cap})
    if config.max_category_spend_share is not None and len(categories) >= 2:
        cat_cap = config.max_category_spend_share * budget
        for cat in categories:
            cat_creators = [c for c in feasible_by_cap if c.content_category == cat]
            prob += (
                pulp.lpSum(
                    z[(c.creator_id, k)] * c.estimated_price_inr
                    for c in cat_creators
                    for k in range(max_slots)
                )
                <= cat_cap,
                f"Category_Cap_{cat}",
            )

    solver = pulp.PULP_CBC_CMD(msg=False)
    status_code = prob.solve(solver)
    status = pulp.LpStatus[status_code]

    # Graceful retry without category cap if category cap caused infeasibility.
    if status != "Optimal" and config.max_category_spend_share is not None and len(categories) >= 2:
        diagnostics.append(
            f"Category spend cap ({config.max_category_spend_share*100:.0f}%) made the problem infeasible; "
            "re-solved without category cap."
        )
        relaxed_cfg = OptimisationConfig(**{**config.to_dict(), "max_category_spend_share": None})
        relaxed_plan = optimise_campaign_budget(scored_creators, relaxed_cfg)
        relaxed_plan.diagnostics = diagnostics + relaxed_plan.diagnostics
        relaxed_plan.constraints_used = config.to_dict()
        return relaxed_plan

    if status != "Optimal":
        return CampaignPlan(
            plan_id=plan_id,
            solver_status=status,
            budget_inr=budget,
            total_spend_inr=0,
            remaining_budget_inr=budget,
            budget_utilisation_pct=0.0,
            objective=config.objective,
            selected_creators=[],
            totals={
                "creator_count": 0,
                "total_sponsored_posts": 0,
                "predicted_views": 0.0,
                "views_low_80": 0.0,
                "views_high_80": 0.0,
                "predicted_engagement": 0.0,
                "eng_low_80": 0.0,
                "eng_high_80": 0.0,
            },
            excluded_summary=excluded_summary,
            constraints_used=config.to_dict(),
            diagnostics=diagnostics + [f"Solver ended with status '{status}'. Relax constraints and retry."],
            price_disclaimer=disclaimer,
            created_at_utc=created_at,
        )

    selected: list[AllocationItem] = []
    tot_spend = 0
    tot_posts = 0
    tot_v = tot_v_lo = tot_v_hi = 0.0
    tot_e = tot_e_lo = tot_e_hi = 0.0
    v_lo_var = v_hi_var = e_lo_var = e_hi_var = 0.0
    s_adj = config.sponsored_adjustment

    for c in feasible_by_cap:
        posts = sum(int(round(pulp.value(z[(c.creator_id, k)]) or 0)) for k in range(max_slots))
        if posts <= 0:
            continue

        # Apply matching diminishing returns & optional sponsored adjustment so numbers reconcile.
        decay_sum = sum(config.repeat_post_decay ** k for k in range(posts)) * s_adj
        pv = c.predicted_views * decay_sum
        pv_lo = c.views_low_80 * decay_sum
        pv_hi = c.views_high_80 * decay_sum
        pe = c.predicted_engagement * decay_sum
        pe_lo = c.eng_low_80 * decay_sum
        pe_hi = c.eng_high_80 * decay_sum
        spend = int(c.estimated_price_inr * posts)

        # Accumulate per-creator variance under independence across creators (posts by same creator are correlated).
        v_lo_var += max(pv - pv_lo, 0.0) ** 2
        v_hi_var += max(pv_hi - pv, 0.0) ** 2
        e_lo_var += max(pe - pe_lo, 0.0) ** 2
        e_hi_var += max(pe_hi - pe, 0.0) ** 2

        rationale = (
            f"Allocated {posts} post(s) at ₹{c.estimated_price_inr:,}/post ({c.price_source}) "
            f"for {pe:,.0f} expected engagements and {pv:,.0f} expected views. "
            f"Composite {c.composite_score:.1f}/100 | Trend: {c.trend_score:.0f} ({c.momentum_label}) | "
            f"Relevance: {c.brand_relevance_score:.0f} | Risk: {c.audit_risk_score:.0f}."
        )
        if c.agent_conflict:
            rationale += f" Disagreement noted: {c.conflict_reason}."

        selected.append(
            AllocationItem(
                creator_id=c.creator_id,
                content_category=c.content_category,
                dominant_format=c.dominant_format,
                sponsored_posts=posts,
                unit_price_inr=c.estimated_price_inr,
                total_spend_inr=spend,
                price_source=c.price_source,
                predicted_views=round(pv, 1),
                views_low_80=round(pv_lo, 1),
                views_high_80=round(pv_hi, 1),
                predicted_engagement=round(pe, 1),
                eng_low_80=round(pe_lo, 1),
                eng_high_80=round(pe_hi, 1),
                trend_score=c.trend_score,
                momentum_label=c.momentum_label,
                brand_relevance_score=c.brand_relevance_score,
                audit_risk_score=c.audit_risk_score,
                composite_score=c.composite_score,
                recommendation_confidence=c.recommendation_confidence,
                agent_conflict=c.agent_conflict,
                conflict_reason=c.conflict_reason,
                selection_rationale=rationale,
            )
        )

        tot_spend += spend
        tot_posts += posts
        tot_v += pv
        tot_v_lo += pv_lo
        tot_v_hi += pv_hi
        tot_e += pe
        tot_e_lo += pe_lo
        tot_e_hi += pe_hi

    selected.sort(key=lambda item: item.total_spend_inr, reverse=True)
    remaining = max(budget - tot_spend, 0.0)
    util_pct = (tot_spend / budget) * 100.0 if budget > 0 else 0.0

    return CampaignPlan(
        plan_id=plan_id,
        solver_status="Optimal",
        budget_inr=budget,
        total_spend_inr=tot_spend,
        remaining_budget_inr=round(remaining, 2),
        budget_utilisation_pct=round(util_pct, 2),
        objective=config.objective,
        selected_creators=selected,
        totals={
            "creator_count": float(len(selected)),
            "total_sponsored_posts": float(tot_posts),
            "predicted_views": round(tot_v, 1),
            "views_low_80": round(tot_v_lo, 1),
            "views_high_80": round(tot_v_hi, 1),
            "rss_views_low_80": round(max(tot_v - math.sqrt(v_lo_var), 0.0), 1),
            "rss_views_high_80": round(tot_v + math.sqrt(v_hi_var), 1),
            "predicted_engagement": round(tot_e, 1),
            "eng_low_80": round(tot_e_lo, 1),
            "eng_high_80": round(tot_e_hi, 1),
            "rss_eng_low_80": round(max(tot_e - math.sqrt(e_lo_var), 0.0), 1),
            "rss_eng_high_80": round(tot_e + math.sqrt(e_hi_var), 1),
        },
        excluded_summary=excluded_summary,
        constraints_used=config.to_dict(),
        diagnostics=diagnostics,
        price_disclaimer=disclaimer,
        created_at_utc=created_at,
    )
