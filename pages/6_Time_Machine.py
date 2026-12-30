"""Screen 6 — Proof Before Spend: Interactive Rolling Time Machine Backtest."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ml.time_machine import CUTOFFS, run_time_machine
from utils.helpers import apply_app_theme, format_inr, load_data_bundle

st.set_page_config(page_title="Time Machine — SPEND IT RIGHT", page_icon="⏪", layout="wide")
apply_app_theme()

st.title("6 · Time Machine — Proof Before Spend")
st.caption(
    "Rewind history, train strictly on the past, lock in k=5 creator picks with SIMULATED fees, "
    "then reveal what actually happened in the unseen window."
)

col1, col2 = st.columns([1.4, 1.0])
with col1:
    when = st.select_slider(
        "Rewind to cutoff",
        options=CUTOFFS,
        format_func=lambda q: f"{q:.0%} through history",
    )
with col2:
    budget = st.number_input("Campaign Budget (INR)", 200_000, 5_000_000, 1_000_000, 100_000)

if st.button("Make the Plan & Reveal Outcome", type="primary"):
    with st.spinner("Training past-only models and evaluating unseen window..."):
        unified_df, features_df, _ = load_data_bundle()
        res = run_time_machine(features_df, unified_df, when, budget)

    st.subheader(f"Unseen Window: `{res['cutoff']}` → `{res['window_end']}` ({format_inr(budget)}, k={res['k_picks']} picks)")
    table = pd.DataFrame(res["strategies"]).T.reset_index().rename(columns={"index": "strategy"})
    table["picks"] = table["picks"].apply(lambda xs: ", ".join(xs))

    fig = px.bar(
        table,
        x="strategy",
        y="per_lakh",
        color="strategy",
        text_auto=",.0f",
        color_discrete_map={
            "model_rf": "#0D9488",
            "model_hgb": "#2563EB",
            "recent_average": "#F59E0B",
            "most_followed": "#94A3B8",
        },
        title="Realised Engagement per ₹1 Lakh (Equal k=5 Picks)",
    )
    fig.update_layout(height=360, showlegend=False, yaxis_title="Engagement / ₹1 Lakh")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.info(
        "Engagement equals the sum of each selected creator's actual mean post engagement inside "
        "the unseen window. All fees are **SIMULATED** strictly from pre-cutoff history."
    )
