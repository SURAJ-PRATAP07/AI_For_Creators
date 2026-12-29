"""Grounded LLM explanation layer (`llm/explanation_engine.py`).

Generates clear, marketing-friendly campaign summaries strictly grounded in
actual stored `CampaignPlan` and agent outputs. Explicitly forbids inventing
any numbers or accusing creators of fraud.
"""

from __future__ import annotations

import json
from typing import Any

from llm.client import call_llm_text, is_llm_configured


def _deterministic_summary(brief: dict[str, Any], plan: dict[str, Any]) -> str:
    """Fact-only grounded summary when LLM is unavailable."""
    selected = plan.get("selected_creators", [])
    totals = plan.get("totals", {})
    if not selected:
        return (
            f"No feasible plan was generated (status: {plan.get('solver_status')}). "
            f"{' '.join(plan.get('diagnostics', []))}"
        )
    names = ", ".join(f"{c['creator_id']} ({c['sponsored_posts']} post(s))" for c in selected[:5])
    return (
        f"For **{brief.get('product', 'your campaign')}** targeting **{brief.get('target_audience', 'your audience')}**, "
        f"the optimiser allocated **₹{plan['total_spend_inr']:,}** out of **₹{plan['budget_inr']:,.0f}** "
        f"(**{plan['budget_utilisation_pct']:.1f}%** utilisation) across **{int(totals.get('creator_count', 0))} creators** "
        f"({int(totals.get('total_sponsored_posts', 0))} sponsored posts): {names}. "
        f"Expected total engagement: **{totals.get('predicted_engagement', 0):,.0f}** "
        f"[80%: {totals.get('eng_low_80', 0):,.0f}–{totals.get('eng_high_80', 0):,.0f}] and expected views: "
        f"**{totals.get('predicted_views', 0):,.0f}**. "
        "Note: all creator fees are labelled `SIMULATED` benchmarks in INR."
    )


def generate_campaign_explanation(
    brief: dict[str, Any],
    plan: dict[str, Any],
    trends: dict[str, Any],
) -> tuple[str, str]:
    """Return `(explanation_markdown, source_label)` strictly grounded in real plan data."""
    ok, provider = is_llm_configured()
    if not ok:
        return _deterministic_summary(brief, plan), "deterministic_grounded"

    context = {
        "brief": {
            "product": brief.get("product"),
            "target_audience": brief.get("target_audience"),
            "budget_inr": plan.get("budget_inr"),
            "objective": plan.get("objective"),
            "preferred_categories": brief.get("preferred_categories"),
            "risk_tolerance": brief.get("risk_tolerance"),
        },
        "plan_summary": {
            "solver_status": plan.get("solver_status"),
            "total_spend_inr": plan.get("total_spend_inr"),
            "budget_utilisation_pct": plan.get("budget_utilisation_pct"),
            "totals": plan.get("totals"),
            "excluded_summary": plan.get("excluded_summary"),
            "diagnostics": plan.get("diagnostics"),
        },
        "selected_creators": [
            {
                "creator_id": c["creator_id"],
                "category": c["content_category"],
                "posts": c["sponsored_posts"],
                "spend_inr_simulated": c["total_spend_inr"],
                "predicted_views": c["predicted_views"],
                "predicted_engagement": c["predicted_engagement"],
                "trend_score": c["trend_score"],
                "momentum": c["momentum_label"],
                "brand_relevance": c["brand_relevance_score"],
                "audit_risk": c["audit_risk_score"],
                "confidence": c["recommendation_confidence"],
                "agent_conflict": c["agent_conflict"],
                "conflict_reason": c["conflict_reason"],
            }
            for c in plan.get("selected_creators", [])
        ],
        "category_trends": {
            cat: {
                "trend_score": t["trend_score"],
                "momentum": t["momentum_label"],
                "eng_growth_pct": t["engagement_growth_pct"],
            }
            for cat, t in trends.items()
        },
    }

    prompt = (
        "You are a senior marketing strategist explaining an AI-generated creator campaign plan "
        "to a non-technical brand manager.\n"
        "STRICT GROUNDING RULES:\n"
        "- Use ONLY numbers and creator IDs present in the JSON context below. Never invent statistics.\n"
        "- Clearly note that creator prices are SIMULATED benchmarks.\n"
        "- Mention any agent disagreements or risks neutrally (never accuse any creator of fraud).\n"
        "- Keep it concise (4–6 bullet points or 2 short paragraphs), focused on business decisions.\n\n"
        f"JSON CONTEXT:\n{json.dumps(context, indent=2)}"
    )
    try:
        text = call_llm_text(prompt, temperature=0.2)
        return text, f"llm_{provider}"
    except Exception as exc:
        return (
            f"{_deterministic_summary(brief, plan)}\n\n*(LLM explanation unavailable: {exc})*",
            "deterministic_fallback",
        )
