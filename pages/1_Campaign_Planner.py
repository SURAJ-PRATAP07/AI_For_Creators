"""Screen 1 — Conversational Campaign Brief & Planner."""

from __future__ import annotations

import streamlit as st

from llm.explanation_engine import generate_campaign_explanation
from llm.goal_parser import KNOWN_CATEGORIES, CampaignBrief, parse_campaign_brief
from utils.database import save_campaign_run
from utils.helpers import (
    apply_app_theme,
    ensure_active_run_in_session,
    format_compact,
    format_inr,
    run_full_campaign_pipeline,
)

st.set_page_config(page_title="Campaign Planner — SPEND IT RIGHT", page_icon="📝", layout="wide")
apply_app_theme()

st.title("1 · Campaign Brief & Planner")
st.caption("Describe your campaign in plain English. No lengthy forms required.")

EXAMPLE_PROMPTS = [
    "We are launching a sunscreen brand targeting college students aged 18–25 in India. Our total budget is ₹10,00,000. Our primary objective is maximum engagement. We prefer authentic creators who make skincare, lifestyle and college-related content.",
    "Promote a budget wireless earbuds launch for young Indian tech enthusiasts. Budget is ₹6 lakh, objective is maximum views and reach, with low risk tolerance.",
    "Grow awareness for a clean protein bar among college fitness fans in India with ₹8,00,000 budget, prioritising engagement and fitness or lifestyle creators.",
]

st.markdown("**Quick example briefs:**")
ex_cols = st.columns(3)
for idx, ex in enumerate(EXAMPLE_PROMPTS):
    if ex_cols[idx].button(f"Use Example {idx + 1}", key=f"ex_{idx}", use_container_width=True):
        st.session_state["brief_input"] = ex

raw_prompt = st.text_area(
    "Describe your campaign goal & budget",
    value=st.session_state.get("brief_input", EXAMPLE_PROMPTS[0]),
    height=115,
    placeholder="Example: Launching a sunscreen brand targeting college students in India, ₹10 lakh budget, max engagement...",
)

col_parse, _ = st.columns([1.2, 3])
if col_parse.button("Extract Structured Brief", type="primary", use_container_width=True):
    with st.spinner("Parsing campaign brief..."):
        try:
            parsed = parse_campaign_brief(raw_prompt)
            st.session_state["parsed_brief"] = parsed.to_dict()
        except Exception as exc:
            st.error(f"Could not parse brief: {exc}")

if "parsed_brief" in st.session_state:
    pb = st.session_state["parsed_brief"]
    st.divider()
    st.subheader("Confirm Structured Brief")
    st.caption(f"Extraction source: `{pb.get('parse_source')}` — {pb.get('parse_note', '')}")

    if pb.get("clarifications_needed"):
        for q in pb["clarifications_needed"]:
            st.warning(f"Clarification needed: {q}")

    c1, c2, c3 = st.columns(3)
    with c1:
        product = st.text_input("Product", value=pb.get("product", ""))
        audience = st.text_input("Target Audience", value=pb.get("target_audience", ""))
    with c2:
        budget_inr = st.number_input(
            "Total Budget (INR)",
            min_value=50_000,
            max_value=50_000_000,
            value=int(pb.get("budget_inr", 1_000_000)),
            step=50_000,
        )
        objective = st.selectbox(
            "Primary Objective",
            options=["engagement", "views"],
            index=0 if pb.get("objective") == "engagement" else 1,
        )
    with c3:
        risk_tolerance = st.selectbox(
            "Risk Tolerance",
            options=["low", "medium", "high"],
            index=["low", "medium", "high"].index(pb.get("risk_tolerance", "medium")),
        )
        preferred_categories = st.multiselect(
            "Preferred Categories",
            options=KNOWN_CATEGORIES,
            default=[c for c in pb.get("preferred_categories", []) if c in KNOWN_CATEGORIES],
        )

    if st.button("Generate AI Campaign Plan", type="primary", use_container_width=True):
        confirmed = CampaignBrief(
            brief_id=pb["brief_id"],
            raw_prompt=raw_prompt.strip(),
            product=product.strip() or "Campaign",
            target_audience=audience.strip() or "Target audience",
            budget_inr=float(budget_inr),
            objective=objective,
            preferred_categories=preferred_categories,
            restrictions=pb.get("restrictions", ""),
            risk_tolerance=risk_tolerance,
            parse_source=pb.get("parse_source", "manual_edit"),
            parse_note="Confirmed by manager",
        )
        with st.spinner("Running Trend Scout, Influencer Intel (ML), Campaign Auditor & MILP Optimiser..."):
            result = run_full_campaign_pipeline(confirmed)
            explanation, exp_source = generate_campaign_explanation(
                result["brief"], result["plan"], result["trends"]
            )
            result["explanation"] = explanation
            result["explanation_source"] = exp_source
            save_campaign_run(
                run_id=result["run_id"],
                brief_dict=result["brief"],
                plan_dict=result["plan"],
                trends_dict=result["trends"],
                scored_creators_list=result["scored_creators"],
                change_note="Initial campaign plan from brief",
            )
            st.session_state["active_run"] = result
            st.session_state["parsed_brief"] = confirmed.to_dict()
            st.success(f"Campaign plan `{result['run_id']}` generated and saved!")

active = ensure_active_run_in_session()
if active:
    st.divider()
    plan = active["plan"]
    totals = plan.get("totals", {})
    st.subheader("Latest Generated Plan Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Solver Status", plan["solver_status"])
    k2.metric("Budget Spent", format_inr(plan["total_spend_inr"]), f"{plan['budget_utilisation_pct']:.1f}% utilised")
    k3.metric("Predicted Engagement", format_compact(totals.get("predicted_engagement", 0)), f"80%: {format_compact(totals.get('eng_low_80', 0))}–{format_compact(totals.get('eng_high_80', 0))}")
    k4.metric("Predicted Views", format_compact(totals.get("predicted_views", 0)), f"{int(totals.get('creator_count', 0))} creators · {int(totals.get('total_sponsored_posts', 0))} posts")

    if active.get("explanation"):
        st.markdown("#### Strategist Summary (Grounded)")
        st.markdown(active["explanation"])
        st.caption(f"Summary source: `{active.get('explanation_source', 'saved')}` · Open **2 Agent Analysis**, **3 Campaign Recommendations**, or **4 AI Copilot** in the sidebar to inspect or refine.")
