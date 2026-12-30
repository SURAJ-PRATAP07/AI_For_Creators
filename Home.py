"""SPEND IT RIGHT — Home Entrypoint (`Home.py`).

Multi-page Streamlit SaaS application for AI-native creator campaign planning.
Run locally with:
    streamlit run Home.py
"""

from __future__ import annotations

import streamlit as st

from llm.client import is_llm_configured
from utils.database import list_recent_runs
from utils.helpers import (
    apply_app_theme,
    ensure_active_run_in_session,
    format_compact,
    format_inr,
    load_evaluation_artifacts,
)

st.set_page_config(
    page_title="SPEND IT RIGHT — AI Creator Campaign Co-Pilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_app_theme()

st.markdown(
    """
    <div class="sir-hero">
        <h1>SPEND IT RIGHT</h1>
        <p>AI-Native Creator Campaign Planning Co-Pilot · EnCode 2027 Hackathon with Live2.ai</p>
    </div>
    """,
    unsafe_allow_html=True,
)

artifacts = load_evaluation_artifacts()
eda = artifacts.get("eda") or {}
ev = artifacts.get("eval") or {}
bt = artifacts.get("backtest") or {}

# Top KPI Snapshot (strictly from real saved artifacts)
c1, c2, c3, c4 = st.columns(4)
with c1:
    rows = eda.get("validation_report", {}).get("row_count", 0)
    creators = eda.get("validation_report", {}).get("creator_count", 0)
    st.metric("Historical Posts", f"{rows:,}", f"{creators} creators")
with c2:
    cov = ev.get("views", {}).get("interval_coverage", {}).get("empirical_coverage")
    st.metric("80% PI Coverage", f"{cov * 100:.1f}%" if cov is not None else "N/A", "Views · unseen test")
with c3:
    llm_b = ev.get("views", {}).get("baseline_llm", {})
    if llm_b.get("status") == "executed":
        ml_mae = llm_b["trained_model_metrics_same_subset"]["mae"]
        gem_mae = llm_b["metrics_on_subset"]["mae"]
        gain = (gem_mae - ml_mae) / gem_mae * 100.0
        n_sub = llm_b["metrics_on_subset"]["n_samples"]
        st.metric(
            "ML vs. Gemini",
            f"{gain:+.1f}%",
            f"MAE gain (n={n_sub} random test)",
        )
    else:
        st.metric("ML vs. Gemini", "Pending Key", "Add key in Secrets")
with c4:
    bt_sum = bt.get("summary") or {}
    if bt_sum.get("windows_total"):
        st.metric(
            "HGB Backtest Wins",
            f"{bt_sum['hgb_wins_vs_most_followed']}/{bt_sum['windows_total']}",
            f"Avg {bt_sum['hgb_avg_lift_vs_most_followed_pct']:+.1f}% vs. top-followed",
        )
    elif bt.get("comparison", {}).get("realised_engagement_per_lakh_lift_pct") is not None:
        lift = bt["comparison"]["realised_engagement_per_lakh_lift_pct"]
        st.metric("Backtest Lift", f"+{lift:.1f}%", "Eng / ₹1L vs. top-followed")
    else:
        st.metric("Backtest Lift", "N/A", "Run phase4_backtest.py")

st.divider()

col_left, col_right = st.columns([1.35, 1.0])

with col_left:
    st.subheader("How It Works")
    st.markdown(
        """
        1. **Campaign Planner** — Describe your launch goal and budget in plain English. The LLM extracts a structured brief automatically.
        2. **AI Agent Analysis** — Three specialist agents jointly evaluate every creator:
           - **Trend Scout**: category momentum & time-series trends (*Statsmodels*, within-creator growth).
           - **Influencer Intel**: predicted next-post views & engagement from our **trained ML model** with calibrated 80% ranges.
           - **Campaign Auditor**: anomaly risk signals (*IsolationForest*) & brand-content relevance (*TF-IDF*).
        3. **Recommended Campaign Plan** — A PuLP **MILP Budget Optimiser** picks the optimal creator mix and post counts under real constraints.
        4. **AI Co-Pilot** — Challenge any recommendation or change the budget in natural language (*e.g., "Reduce budget to ₹6 lakh"*). The solver genuinely re-optimises.
        5. **Model Evaluation** — Full temporal tests, baseline comparisons, interval calibration, and historical backtest for judges.
        """
    )

    llm_ok, llm_info = is_llm_configured()
    if llm_ok:
        st.markdown(f'<span class="sir-badge-ok">LLM Active: {llm_info.upper()}</span> &nbsp; <span class="sir-badge">Creator Fees: SIMULATED INR Benchmarks</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="sir-badge">LLM Key Not Set — Deterministic Fallbacks Active</span> &nbsp; <span class="sir-badge">Creator Fees: SIMULATED INR Benchmarks</span>', unsafe_allow_html=True)

with col_right:
    st.subheader("Active Campaign Snapshot")
    active = ensure_active_run_in_session()
    if active:
        plan = active["plan"]
        brief = active["brief"]
        totals = plan.get("totals", {})
        st.success(f"**{brief.get('product', 'Campaign')}** · `{plan.get('solver_status')}`")
        m1, m2 = st.columns(2)
        m1.metric("Allocated Spend", format_inr(plan["total_spend_inr"]), f"{plan['budget_utilisation_pct']:.1f}% of {format_inr(plan['budget_inr'])}")
        m2.metric("Expected Engagement", format_compact(totals.get("predicted_engagement", 0)), f"{int(totals.get('creator_count', 0))} creators · {int(totals.get('total_sponsored_posts', 0))} posts")
        st.caption(f"Last change: {active.get('change_note', 'Initial plan')}")
    else:
        st.info("No campaign plan generated yet. Open **1 Campaign Planner** from the sidebar to enter your first brief.")

    recent = list_recent_runs(limit=4)
    if recent:
        st.markdown("**Recent Saved Runs (SQLite)**")
        for r in recent:
            st.caption(f"• `{r['run_id']}` — {r['product']} · {format_inr(r['budget_inr'])} ({r['objective']}) — {r['change_note']}")

st.divider()
st.caption(
    "Data source: Public YouTube posts collected via official YouTube Data API v3 (`CR_001`–`CR_058`, anonymised). "
    "All sponsorship prices are explicitly labelled **SIMULATED**. Anomaly flags indicate statistical risk signals to review — never accusations of fraud."
)
