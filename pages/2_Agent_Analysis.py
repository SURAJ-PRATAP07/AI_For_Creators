"""Screen 2 — Multi-Agent AI Analysis (Trend Scout, Influencer Intel, Campaign Auditor, Conflict Resolution)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import apply_app_theme, ensure_active_run_in_session, load_evaluation_artifacts

st.set_page_config(page_title="Agent Analysis — SPEND IT RIGHT", page_icon="🧠", layout="wide")
apply_app_theme()

st.title("2 · AI Agent Analysis & Conflict Resolution")
st.caption("Transparent view of how all three specialist agents jointly shape every creator recommendation.")

active = ensure_active_run_in_session()
if not active:
    st.info("No active campaign run yet. Please generate a plan on **1 Campaign Planner** first.")
    st.stop()

trends = active["trends"]
scored = active["scored_creators"]
df = pd.DataFrame(scored)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Agent 1 · Trend Scout", "Agent 2 · Influencer Intel", "Agent 3 · Campaign Auditor", "Conflict Resolution"]
)

with tab1:
    st.subheader("Category Trend Momentum (Same-Store Within-Creator Analysis)")
    st.caption("Excludes uploads < 3 days old to avoid maturity bias and compares each creator against their own prior window.")
    t_df = pd.DataFrame(list(trends.values())).sort_values("trend_score", ascending=True)
    fig = px.bar(
        t_df,
        x="trend_score",
        y="content_category",
        orientation="h",
        color="momentum_label",
        color_discrete_map={"growing": "#0D9488", "stable": "#3B82F6", "declining": "#F59E0B"},
        text="trend_score",
        hover_data=["views_growth_pct", "engagement_growth_pct", "confidence", "forecast_method"],
        title="Category Trend Score (0–100)",
    )
    fig.update_layout(height=360, xaxis_range=[0, 105], yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        t_df[[
            "content_category", "trend_score", "momentum_label",
            "engagement_growth_pct", "views_growth_pct", "confidence",
            "forecast_method", "limitations",
        ]].sort_values("trend_score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

with tab2:
    st.subheader("Trained ML Predictions & 80% Uncertainty Ranges")
    eval_meta = (load_evaluation_artifacts().get("eval") or {})
    si_meta = eval_meta.get("split_info") or {}
    total_trained_rows = (
        int(si_meta.get("train_rows", 0))
        + int(si_meta.get("val_rows", 0))
        + int(si_meta.get("test_rows", 0))
    )
    model_ver = eval_meta.get("model_version", "saved")
    rows_label = f"{total_trained_rows:,} mature historical posts" if total_trained_rows else "saved chronological posts"
    st.caption(
        f"Generated dynamically by our saved Random Forest models (`{model_ver}`) "
        f"trained chronologically on **{rows_label}**."
    )
    top_n = st.slider("Number of creators to display (sorted by predicted engagement)", 8, min(30, len(df)), 15)
    intel_df = df.sort_values("predicted_engagement", ascending=False).head(top_n)
    fig_i = go.Figure()
    fig_i.add_trace(
        go.Bar(
            name="Predicted Engagement (80% PI)",
            x=intel_df["creator_id"],
            y=intel_df["predicted_engagement"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=intel_df["eng_high_80"] - intel_df["predicted_engagement"],
                arrayminus=intel_df["predicted_engagement"] - intel_df["eng_low_80"],
                visible=True,
                color="#475569",
            ),
            marker_color="#0D9488",
        )
    )
    fig_i.update_layout(height=390, yaxis_title="Predicted Engagement (likes + comments)", xaxis_title="Creator (anonymised)")
    st.plotly_chart(fig_i, use_container_width=True)
    st.dataframe(
        df[[
            "creator_id", "content_category", "dominant_format",
            "predicted_views", "views_low_80", "views_high_80",
            "predicted_engagement", "delta_eng_vs_avg_pct", "intel_confidence",
        ]].sort_values("predicted_engagement", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    st.subheader("Reliability Risk Signals & Brand-Content Relevance")
    st.warning("Unusual engagement patterns flagged by IsolationForest / statistical checks are **risk signals to review**, NOT proof of fake followers or fraud.")
    fig_a = px.scatter(
        df,
        x="brand_relevance_score",
        y="audit_risk_score",
        color="data_sufficiency",
        size="predicted_engagement",
        hover_name="creator_id",
        hover_data=["content_category", "eligible", "estimated_price_inr"],
        color_discrete_map={"sufficient": "#0D9488", "limited": "#F59E0B", "insufficient": "#EF4444"},
        title="Brand Relevance vs. Audit Risk Signal (bubble size = predicted engagement)",
    )
    fig_a.update_layout(height=420, xaxis_title="Brand Relevance (0–100)", yaxis_title="Audit Risk Signal (0–100, lower is better)")
    st.plotly_chart(fig_a, use_container_width=True)

    flagged = df[df["risk_flags"].apply(lambda x: len(x) > 0)].copy()
    if not flagged.empty:
        st.markdown(f"**Creators with Review Signals ({len(flagged)}):**")
        flagged["flags_text"] = flagged["risk_flags"].apply(lambda xs: " | ".join(xs))
        st.dataframe(
            flagged[["creator_id", "content_category", "audit_risk_score", "brand_relevance_score", "data_sufficiency", "flags_text"]],
            use_container_width=True,
            hide_index=True,
        )

with tab4:
    st.subheader("Unified Conflict Resolution & Eligibility Matrix")
    conflict_count = int(df["agent_conflict"].sum())
    eligible_count = int(df["eligible"].sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Evaluated", len(df))
    m2.metric("Eligible Creators", eligible_count, f"{len(df) - eligible_count} excluded by rules")
    m3.metric("Agent Disagreements", conflict_count, "Confidence downgraded honestly")

    filter_mode = st.radio(
        "Filter creators",
        ["All", "Eligible Only", "Conflicts Flagged", "Excluded"],
        horizontal=True,
    )
    view_df = df.copy()
    if filter_mode == "Eligible Only":
        view_df = view_df[view_df["eligible"]]
    elif filter_mode == "Conflicts Flagged":
        view_df = view_df[view_df["agent_conflict"]]
    elif filter_mode == "Excluded":
        view_df = view_df[~view_df["eligible"]]

    st.dataframe(
        view_df[[
            "creator_id", "content_category", "eligible", "composite_score",
            "value_per_lakh_inr", "trend_score", "brand_relevance_score",
            "audit_risk_score", "agent_conflict", "recommendation_confidence",
            "conflict_reason", "ineligibility_reason",
        ]],
        use_container_width=True,
        hide_index=True,
    )
