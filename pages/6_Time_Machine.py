import pandas as pd
import streamlit as st
from ml.time_machine import CUTOFFS, run_time_machine
from utils.config import FEATURES_PARQUET, UNIFIED_POSTS_PARQUET

st.title("Time Machine")
st.caption("Plan using only the past, then reveal what happened. Fees are SIMULATED.")
when = st.select_slider("Rewind to", CUTOFFS, format_func=lambda q: f"{q:.0%} through history")
budget = st.number_input("Budget (₹)", 200_000, 5_000_000, 1_000_000, 100_000)
if st.button("Make the plan and reveal", type="primary"):
    r = run_time_machine(pd.read_parquet(FEATURES_PARQUET), pd.read_parquet(UNIFIED_POSTS_PARQUET), when, budget)
    st.subheader(f"{r['cutoff']} to {r['window_end']}")
    table = pd.DataFrame(r["strategies"]).T
    st.dataframe(table, use_container_width=True)
    st.bar_chart(table["per_lakh"].astype(float))
    st.info("Engagement is the sum of each pick's average post in the window. This tests the predictor, not all agents.")
