"""Screen 3 — Recommended Campaign Plan & Interactive Constraint Re-Optimisation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from llm.explanation_engine import generate_campaign_explanation
from llm.goal_parser import CampaignBrief
from utils.config import DEFAULT_SCORING_WEIGHTS
from utils.database import save_campaign_run
from utils.helpers import (
    apply_app_theme,
    ensure_active_run_in_session,
    format_compact,
    format_inr,
    run_full_campaign_pipeline,
)

st.set_page_config(page_title="Campaign Recommendations — SPEND IT RIGHT", page_icon="🎯", layout="wide")
apply_app_theme()

st.title("3 · Recommended Campaign Plan")
active = ensure_active_run_in_session()
if not active:
    st.info("No active campaign run yet. Please create one on **1 Campaign Planner** first.")
    st.stop()

brief_dict = active["brief"]
plan = active["plan"]
totals = plan.get("totals", {})

st.markdown(
    f'**{brief_dict.get("product", "Campaign")}** · Target: {brief_dict.get("target_audience", "")} · '
    '<span class="sir-badge">ALL PRICES SIMULATED (INR)</span>',
    unsafe_allow_html=True,
)

# Inline Quick Re-Optimise Panel (always runs the REAL PuLP MILP solver)
with st.expander("Adjust Budget, Objective, Risk Tolerance, or Scoring Weights (Re-Optimises Live)", expanded=False):
    rc1, rc2, rc3, rc4 = st.columns(4)
    new_budget = rc1.number_input("Budget (INR)", min_value=50_000, max_value=50_000_000, value=int(plan["budget_inr"]), step=50_000)
    new_obj = rc2.selectbox("Objective", ["engagement", "views"], index=0 if plan["objective"] == "engagement" else 1)
    new_risk = rc3.selectbox("Risk Tolerance", ["low", "medium", "high"], index=["low", "medium", "high"].index(brief_dict.get("risk_tolerance", "medium")))
    max_posts = rc4.slider("Max Posts / Creator", 1, 5, int(plan["constraints_used"].get("max_posts_per_creator", 3)))

    wc1, wc2, wc3, wc4 = st.columns(4)
    w_intel = wc1.slider("Intel Weight", 0.0, 0.8, float(DEFAULT_SCORING_WEIGHTS["w_intel"]), 0.05)
    w_trend = wc2.slider("Trend Weight", 0.0, 0.6, float(DEFAULT_SCORING_WEIGHTS["w_trend"]), 0.05)
    w_rel = wc3.slider("Relevance Weight", 0.0, 0.6, float(DEFAULT_SCORING_WEIGHTS["w_relevance"]), 0.05)
    w_risk = wc4.slider("Risk Penalty Weight", 0.0, 0.5, float(DEFAULT_SCORING_WEIGHTS["w_risk"]), 0.05)

    ac1, ac2 = st.columns(2)
    obj_mode = ac1.selectbox(
        "Risk-Adjusted Objective Mode",
        ["Balanced (λ=0.0)", "Conservative (λ=0.4)", "Extra Safe (λ=0.8)"],
        index=0,
    )
    lam_val = {"Balanced (λ=0.0)": 0.0, "Conservative (λ=0.4)": 0.4, "Extra Safe (λ=0.8)": 0.8}[obj_mode]
    spons_adj = ac2.slider(
        "Sponsored vs. Organic Assumption (×)",
        min_value=0.50,
        max_value=1.20,
        value=float(plan["constraints_used"].get("sponsored_adjustment", 1.0)),
        step=0.05,
        help="Optional assumption scaling organic predictions for sponsored integrations (1.00× = unadjusted baseline).",
    )

    if st.button("Re-Run MILP Optimisation", type="primary"):
        updated_brief = CampaignBrief.from_dict(brief_dict)
        updated_brief.budget_inr = float(new_budget)
        updated_brief.objective = new_obj
        updated_brief.risk_tolerance = new_risk
        weights = {**DEFAULT_SCORING_WEIGHTS, "w_intel": w_intel, "w_trend": w_trend, "w_relevance": w_rel, "w_risk": w_risk}
        with st.spinner("Re-solving MILP optimisation with new constraints..."):
            res = run_full_campaign_pipeline(
                updated_brief,
                scoring_weights=weights,
                max_posts_per_creator=max_posts,
                risk_aversion_lambda=lam_val,
                sponsored_adjustment=spons_adj,
            )
            exp, exp_src = generate_campaign_explanation(res["brief"], res["plan"], res["trends"])
            res["explanation"] = exp
            res["explanation_source"] = exp_src
            save_campaign_run(
                run_id=res["run_id"],
                brief_dict=res["brief"],
                plan_dict=res["plan"],
                trends_dict=res["trends"],
                scored_creators_list=res["scored_creators"],
                parent_run_id=active.get("run_id"),
                change_note=f"Manual re-optimise: {format_inr(new_budget)}, {new_obj}, risk={new_risk}",
            )
            st.session_state["active_run"] = res
            st.rerun()

# KPI Row
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Budget Spend", format_inr(plan["total_spend_inr"]), f"{plan['budget_utilisation_pct']:.1f}% of {format_inr(plan['budget_inr'])}")
m2.metric("Remaining", format_inr(plan["remaining_budget_inr"]))
m3.metric("Creators / Posts", f"{int(totals.get('creator_count', 0))} / {int(totals.get('total_sponsored_posts', 0))}")
eng_lo_disp = totals.get("rss_eng_low_80", totals.get("eng_low_80", 0))
eng_hi_disp = totals.get("rss_eng_high_80", totals.get("eng_high_80", 0))
v_lo_disp = totals.get("rss_views_low_80", totals.get("views_low_80", 0))
v_hi_disp = totals.get("rss_views_high_80", totals.get("views_high_80", 0))
m4.metric("Expected Engagement", format_compact(totals.get("predicted_engagement", 0)), f"80% RSS: {format_compact(eng_lo_disp)}–{format_compact(eng_hi_disp)}")
m5.metric("Expected Views", format_compact(totals.get("predicted_views", 0)), f"80% RSS: {format_compact(v_lo_disp)}–{format_compact(v_hi_disp)}")

if plan.get("diagnostics"):
    for d in plan["diagnostics"]:
        st.warning(d)

selected = plan.get("selected_creators", [])
if not selected:
    st.error(f"Solver status: `{plan['solver_status']}`. Relax constraints above and re-run.")
    st.stop()

sel_df = pd.DataFrame(selected)

col_l, col_r = st.columns(2)
with col_l:
    fig_s = px.bar(
        sel_df,
        x="creator_id",
        y="total_spend_inr",
        color="content_category",
        text="sponsored_posts",
        title="Budget Allocation per Selected Creator (INR, SIMULATED)",
        hover_data=["unit_price_inr", "audit_risk_score", "brand_relevance_score"],
    )
    fig_s.update_traces(texttemplate="%{text} post(s)", textposition="outside")
    fig_s.update_layout(height=360, yaxis_title="Total Spend (INR)")
    st.plotly_chart(fig_s, use_container_width=True)

with col_r:
    metric_col = "predicted_engagement" if plan["objective"] == "engagement" else "predicted_views"
    lo_col = "eng_low_80" if plan["objective"] == "engagement" else "views_low_80"
    hi_col = "eng_high_80" if plan["objective"] == "engagement" else "views_high_80"
    fig_o = go.Figure(
        go.Bar(
            x=sel_df["creator_id"],
            y=sel_df[metric_col],
            marker_color="#0D9488",
            error_y=dict(
                type="data",
                symmetric=False,
                array=sel_df[hi_col] - sel_df[metric_col],
                arrayminus=sel_df[metric_col] - sel_df[lo_col],
                color="#334155",
            ),
        )
    )
    fig_o.update_layout(height=360, title=f"Expected {plan['objective'].title()} with 80% Intervals", yaxis_title=plan["objective"].title())
    st.plotly_chart(fig_o, use_container_width=True)

st.subheader("Selected Creator Plan & Selection Rationale")
st.dataframe(
    sel_df[[
        "creator_id", "content_category", "sponsored_posts", "unit_price_inr",
        "total_spend_inr", "price_source", "predicted_views", "predicted_engagement",
        "brand_relevance_score", "audit_risk_score", "recommendation_confidence",
        "agent_conflict", "selection_rationale",
    ]],
    use_container_width=True,
    hide_index=True,
)

with st.expander("Excluded Creators Summary & Pricing Disclaimer"):
    ex = plan.get("excluded_summary", {})
    st.write(f"**Candidates Evaluated:** {ex.get('total_candidates', 0)} · **Eligible:** {ex.get('eligible_count', 0)} · **Excluded:** {ex.get('excluded_count', 0)}")
    if ex.get("top_reasons"):
        st.json(ex["top_reasons"])
    st.caption(plan.get("price_disclaimer", ""))

st.subheader("What Would Change My Mind? (Sensitivity Check)")
pick = st.selectbox("Challenge a selected creator", [c["creator_id"] for c in selected])
if pick and st.button("Find Breaking Point"):
    from agents.conflict_resolver import ScoredCreator
    from optimisation.breaking_points import breaking_point
    from optimisation.constraints import OptimisationConfig

    scored_objs = [ScoredCreator(**c) for c in active["scored_creators"]]
    used = plan.get("constraints_used", {})
    cfg = OptimisationConfig(
        budget_inr=float(used.get("budget_inr", plan["budget_inr"])),
        objective=str(used.get("objective", plan["objective"])),
        max_posts_per_creator=int(used.get("max_posts_per_creator", 3)),
        max_budget_share_per_creator=float(used.get("max_budget_share_per_creator", 0.35)),
        min_distinct_creators=int(used.get("min_distinct_creators", 3)),
        max_category_spend_share=used.get("max_category_spend_share", 0.70),
        repeat_post_decay=float(used.get("repeat_post_decay", 0.90)),
        use_multi_agent_modifier=bool(used.get("use_multi_agent_modifier", True)),
        risk_aversion_lambda=float(used.get("risk_aversion_lambda", 0.0)),
        sponsored_adjustment=float(used.get("sponsored_adjustment", 1.0)),
        risk_tolerance=str(used.get("risk_tolerance", brief_dict.get("risk_tolerance", "medium"))),
    )
    res_bp = breaking_point(scored_objs, cfg, pick)
    drop_repl = ", ".join(res_bp["drop_replacements"]) if res_bp["drop_replacements"] else "existing picks absorb budget"
    rise_repl = ", ".join(res_bp["rise_replacements"]) if res_bp["rise_replacements"] else "existing picks absorb budget"
    drop_txt = f"**{res_bp['prediction_drop_pct']}%**" if res_bp["prediction_drop_pct"] else "**> 90%**"
    rise_txt = f"**{res_bp['fee_rise_pct']}%**" if res_bp["fee_rise_pct"] else "**> 200%**"
    st.info(
        f"**{pick}** drops out of the optimal plan if:\n"
        f"- Its predicted performance falls by {drop_txt} *(replacement: {drop_repl})*\n"
        f"- Its fee rises by {rise_txt} *(replacement: {rise_repl})*"
    )
    st.caption("Uses the exact active MILP constraints above (tested in discrete steps).")
