"""Screen 5 — Model Insights, Baselines, Calibration & Backtesting (Judge Technical View)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.config import MODELS_DIR
from utils.helpers import apply_app_theme, format_inr, load_evaluation_artifacts

st.set_page_config(page_title="Model Evaluation — SPEND IT RIGHT", page_icon="🧪", layout="wide")
apply_app_theme()

st.title("5 · Model Insights & Mandatory Evaluation")
st.caption("Complete technical verification across all 4 official evaluation tests — zero fabricated metrics.")

artifacts = load_evaluation_artifacts()
eda = artifacts.get("eda")
ev = artifacts.get("eval")
bt = artifacts.get("backtest")

if not ev or not eda:
    st.error("Evaluation artifacts missing in `models/` or `data/processed/`. Run Phase 1 & Phase 2 scripts first.")
    st.stop()

st.subheader("Dataset & Chronological Split Summary")
val_rep = eda["validation_report"]
si = ev["split_info"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Posts", f"{val_rep['row_count']:,}", f"{val_rep['creator_count']} creators")
c2.metric("Train (70%)", si["train_rows"], si["train_range"][:10] + " → " + si["train_range"].split(" -> ")[1][:10])
c3.metric("Validation (15%)", si["val_rows"], si["val_range"][:10] + " → " + si["val_range"].split(" -> ")[1][:10])
c4.metric("Test (15%)", si["test_rows"], si["test_range"][:10] + " → " + si["test_range"].split(" -> ")[1][:10])

st.divider()
tab_t12, tab_t3, tab_t4, tab_upg, tab_lim = st.tabs(
    ["Temporal & Baselines", "80% Calibration", "Allocation Backtest", "Upgrades & Diagnostics", "Limitations"]
)

with tab_t12:
    st.subheader(f"Test 1 — Chronological Holdout Results (`n = {si['test_rows']}`)")
    rows = []
    for target in ("views", "engagement"):
        sec = ev[target]
        tm = sec["test_metrics"]
        bm = sec["baseline_recent_average"]["test"]
        imp = sec["improvement_vs_recent_avg_pct"]
        rows.append({
            "Target": target.title(),
            "Selected Model": sec["selected_model"],
            "Test MAE": f"{tm['mae']:,.2f}",
            "Recent-Avg MAE": f"{bm['mae']:,.2f}",
            "MAE Gain": f"{imp['test_mae_pct']:+.2f}%",
            "Test RMSE log1p": f"{tm['rmse_log1p']:.4f}",
            "Recent-Avg RMSE log1p": f"{bm['rmse_log1p']:.4f}",
            "RMSE log1p Gain": f"{imp['test_rmse_log1p_pct']:+.2f}%",
            "Test R²": str(tm["r2"]),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    llm_b = ev["views"].get("baseline_llm", {})
    if llm_b.get("status") == "executed":
        st.subheader(
            f"Test 2B — Baseline B: Trained ML vs. {llm_b.get('model')} "
            f"(`n = {llm_b['metrics_on_subset']['n_samples']}` / {llm_b.get('requested_samples', llm_b['metrics_on_subset']['n_samples'])} "
            f"random test posts, parse fails: {llm_b.get('parse_failures', 0)})"
        )
        sub_df = pd.DataFrame([
            {"Predictor": f"Trained ML ({ev['views']['selected_model']})", **llm_b["trained_model_metrics_same_subset"]},
            {"Predictor": f"LLM Baseline ({llm_b.get('model')})", **llm_b["metrics_on_subset"]},
            {"Predictor": "Recent 5-Post Average", **llm_b["recent_avg_metrics_same_subset"]},
        ])
        fig_b = px.bar(sub_df, x="Predictor", y="mae", color="Predictor", text_auto=",.0f", title="MAE on Identical Unseen Test Subset (Lower Is Better)")
        fig_b.update_layout(height=350, showlegend=False, yaxis_title="MAE (views)")
        st.plotly_chart(fig_b, use_container_width=True)
        st.dataframe(sub_df[["Predictor", "mae", "rmse", "median_ae", "r2", "rmse_log1p"]], use_container_width=True, hide_index=True)

    # Validation candidate comparison
    st.subheader("Model Family Selection (Validation Set `RMSE log1p`)")
    cand_rows = []
    for target in ("views", "engagement"):
        for mname, metrics in ev[target]["val_candidates"].items():
            cand_rows.append({"Target": target.title(), "Model": mname, "Val RMSE log1p": metrics["rmse_log1p"], "Val MAE": metrics["mae"]})
    st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)

    # Seen vs. Unseen Creator Generalisation (audit only)
    gen_rows = []
    for target in ("views", "engagement"):
        gen = ev[target].get("generalisation") or {}
        if gen.get("seen_post_metrics"):
            gen_rows.append({"Target": target.title(), "Slice": f"Seen creators ({gen['seen_creators_count']})", "Posts": gen["seen_post_metrics"]["n_samples"], "MAE": f"{gen['seen_post_metrics']['mae']:,.1f}", "RMSE log1p": gen["seen_post_metrics"]["rmse_log1p"], "R²": gen["seen_post_metrics"]["r2"]})
        if gen.get("unseen_post_metrics"):
            gen_rows.append({"Target": target.title(), "Slice": f"Unseen creators ({gen['unseen_creators_count']})", "Posts": gen["unseen_post_metrics"]["n_samples"], "MAE": f"{gen['unseen_post_metrics']['mae']:,.1f}", "RMSE log1p": gen["unseen_post_metrics"]["rmse_log1p"], "R²": gen["unseen_post_metrics"]["r2"]})
    if gen_rows:
        st.subheader("Generalisation: Seen vs. Unseen Creators in Test Set")
        st.dataframe(pd.DataFrame(gen_rows), use_container_width=True, hide_index=True)

with tab_t3:
    st.subheader("Test 3 — Split-Conformal 80% Prediction Interval Calibration")
    v_cov = ev["views"]["interval_coverage"]
    e_cov = ev["engagement"]["interval_coverage"]
    v_ci = f"±{v_cov['binomial_95_margin']*100:.1f}% 95% CI" if "binomial_95_margin" in v_cov else ""
    e_ci = f"±{e_cov['binomial_95_margin']*100:.1f}% 95% CI" if "binomial_95_margin" in e_cov else ""
    k1, k2 = st.columns(2)
    k1.metric("Views 80% PI Coverage", f"{v_cov['empirical_coverage'] * 100:.1f}%", f"err {v_cov['calibration_error'] * 100:+.1f}% ({v_ci}, n={v_cov['n_observations']})")
    k2.metric("Engagement 80% PI Coverage", f"{e_cov['empirical_coverage'] * 100:.1f}%", f"err {e_cov['calibration_error'] * 100:+.1f}% ({e_ci}, n={e_cov['n_observations']})")

    pred_csv = MODELS_DIR / "test_predictions_views.csv"
    if pred_csv.exists():
        pdf = pd.read_csv(pred_csv)
        pdf_sample = pdf.sort_values("actual").reset_index(drop=True)
        pdf_sample["inside_80"] = (pdf_sample["actual"] >= pdf_sample["low_80"]) & (pdf_sample["actual"] <= pdf_sample["high_80"])
        fig_c = px.scatter(
            pdf_sample,
            x="predicted",
            y="actual",
            color="inside_80",
            log_x=True,
            log_y=True,
            hover_data=["creator_id", "content_category", "low_80", "high_80"],
            color_discrete_map={True: "#0D9488", False: "#EF4444"},
            title="Unseen Test Posts: Predicted vs. Actual Views (log scale, colored by inside 80% interval)",
        )
        lim = max(pdf_sample["actual"].max(), pdf_sample["predicted"].max())
        fig_c.add_trace(go.Scatter(x=[100, lim], y=[100, lim], mode="lines", name="Perfect prediction", line=dict(dash="dash", color="#64748B")))
        fig_c.update_layout(height=420)
        st.plotly_chart(fig_c, use_container_width=True)

with tab_t4:
    st.subheader("Test 4 — Rolling Time Machine Backtest (Equal k=5 Picks)")
    if not bt or not bt.get("folds"):
        st.warning("Run `python scripts/phase4_backtest.py` to generate backtest report.")
    else:
        bt_sum = bt.get("summary") or {}
        if bt_sum:
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Windows Tested", f"{bt_sum['windows_total']}", "Rolling past-only cutoffs")
            b2.metric("RF Wins vs. Most-Followed", f"{bt_sum['rf_wins_vs_most_followed']}/{bt_sum['windows_total']}", f"Avg {bt_sum['rf_avg_lift_vs_most_followed_pct']:+.1f}% / ₹1L")
            b3.metric("RF Wins vs. Recent Avg", f"{bt_sum['rf_wins_vs_recent_avg']}/{bt_sum['windows_total']}", f"Avg {bt_sum['rf_avg_lift_vs_recent_avg_pct']:+.1f}% / ₹1L")
            b4.metric("HGB Wins vs. Most-Followed", f"{bt_sum['hgb_wins_vs_most_followed']}/{bt_sum['windows_total']}", f"Avg {bt_sum['hgb_avg_lift_vs_most_followed_pct']:+.1f}% / ₹1L")

        rows = [
            {"cutoff": f["cutoff"], "window_end": f["window_end"], "strategy": n, **{k: v for k, v in x.items() if k != "picks"}}
            for f in bt["folds"]
            for n, x in f["strategies"].items()
        ]
        bt_df = pd.DataFrame(rows)
        fig_bt = px.bar(
            bt_df,
            x="cutoff",
            y="per_lakh",
            color="strategy",
            barmode="group",
            color_discrete_map={
                "model_rf": "#0D9488",
                "model_hgb": "#2563EB",
                "recent_average": "#F59E0B",
                "most_followed": "#94A3B8",
            },
            title=f"Realised Engagement per ₹1 Lakh Across {bt_sum.get('windows_total', len(bt['folds']))} Unseen Rolling Windows",
        )
        fig_bt.update_layout(height=360, xaxis_title="Cutoff Date", yaxis_title="Engagement / ₹1 Lakh")
        st.plotly_chart(fig_bt, use_container_width=True)
        st.dataframe(bt_df, use_container_width=True, hide_index=True)
        st.caption(bt["note"])

with tab_upg:
    st.subheader("Verified Model Upgrades, Bootstrap CIs & Error Diagnostics")
    base = artifacts.get("baseline")
    exp = artifacts.get("experiments")

    if base:
        st.markdown(f"**Old Baseline (`{base.get('model_version')}`) vs. Current Production (`{ev.get('model_version')}`)**")
        cmp_rows = []
        for target in ("views", "engagement"):
            b_sec, n_sec = base[target], ev[target]
            cmp_rows.append({
                "Target": target.title(),
                "Old Model": b_sec["selected_model"],
                "New Model": n_sec["selected_model"],
                "Old Test MAE": f"{b_sec['test_metrics']['mae']:,.1f}",
                "New Test MAE": f"{n_sec['test_metrics']['mae']:,.1f}",
                "Old RMSE log1p": b_sec["test_metrics"]["rmse_log1p"],
                "New RMSE log1p": n_sec["test_metrics"]["rmse_log1p"],
                "Old 80% Cov": f"{b_sec['interval_coverage']['empirical_coverage']*100:.1f}%",
                "New 80% Cov": f"{n_sec['interval_coverage']['empirical_coverage']*100:.1f}%",
            })
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    # Slice calibration breakdown from active production model
    slice_target = st.radio("Slice Calibration Target", ["views", "engagement"], horizontal=True)
    sl = ev[slice_target].get("slice_coverage")
    if sl:
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown("**By Seen / Unseen Creator**")
            st.dataframe(pd.DataFrame([{"Slice": k, **v} for k, v in sl["by_seen_status"].items()]), use_container_width=True, hide_index=True)
        with sc2:
            st.markdown("**By Creator Size Tercile**")
            st.dataframe(pd.DataFrame([{"Slice": k, **v} for k, v in sl["by_creator_size"].items()]), use_container_width=True, hide_index=True)
        with sc3:
            st.markdown("**By Content Category**")
            st.dataframe(pd.DataFrame([{"Slice": k, **v} for k, v in sl["by_category"].items()]), use_container_width=True, hide_index=True)

    if exp:
        e_sec = exp[slice_target]
        st.markdown(f"**Controlled Benchmark & Paired Bootstrap CIs (`{slice_target.title()}` vs. `rf_log1p`)**")
        boot_rows = []
        for mname, br in e_sec.get("bootstrap_vs_rf_log1p", {}).items():
            d = br["rmse_log1p"]
            status = "Sig. Better" if d["significant_better"] else "Sig. Worse" if d["significant_worse"] else "Tied (95% CI spans 0)"
            boot_rows.append({
                "Candidate": mname,
                "Δ RMSE log1p": f"{d['diff']:+.4f}",
                "95% CI": f"[{d['ci_low_95']:+.4f}, {d['ci_high_95']:+.4f}]",
                "Verdict": status,
                "Fit (ms)": e_sec["models"].get(mname, {}).get("fit_ms", 0),
            })
        st.dataframe(pd.DataFrame(boot_rows), use_container_width=True, hide_index=True)

        ac1, ac2 = st.columns(2)
        with ac1:
            ab_df = pd.DataFrame(e_sec.get("feature_ablation", []))
            if not ab_df.empty:
                fig_ab = px.bar(
                    ab_df,
                    x="val_delta_rmse_log1p",
                    y="dropped_group",
                    orientation="h",
                    title=f"Feature-Group Ablation ({slice_target.title()} — Δ Val RMSE log1p When Dropped)",
                )
                fig_ab.update_layout(height=320, yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_ab, use_container_width=True)
        with ac2:
            cv_rows = [{"Model": k, **v} for k, v in e_sec.get("creator_grouped_5fold_cv", {}).items()]
            if cv_rows:
                st.markdown(f"**Creator-Grouped 5-Fold CV (`{slice_target.title()}`, Train+Val)**")
                st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)
            t50 = e_sec.get("top50_errors_summary", {})
            if t50:
                st.markdown(
                    f"**Top-50 Error Concentration (`{slice_target.title()}`):** "
                    f"`{t50.get('share_of_total_sse_pct', 0)}%` of SSE and "
                    f"`{t50.get('share_of_total_abs_error_pct', 0)}%` of absolute error "
                    f"({t50.get('under_predictions', 0)} under-predictions vs. {t50.get('over_predictions', 0)} over-predictions)."
                )
        st.caption(
            "Median vs. mean note: `expm1(log1p)` predicts typical-post (P50) outcomes. "
            f"Test sum(actual)/sum(P50) = **{ev[slice_target].get('sum_actual_over_pred_p50', 'N/A')}×**. "
            "Unclipped/naive Duan smearing over-corrects sharply on viral outliers (see `models/experiment_report.json`), "
            "so we keep honest P50 point estimates."
        )
    else:
        st.info("Run `python scripts/phase2_experiments.py` to populate benchmark & ablation diagnostics.")

with tab_lim:
    st.subheader("Documented Limitations & Governance")
    for lim in ev.get("limitations", []):
        st.markdown(f"- {lim}")
    st.markdown("- All creator fees are explicitly labelled `SIMULATED` INR benchmarks (`docs/data_sources.md`).")
    st.markdown("- Top features for **Views**: " + ", ".join(f"`{f['feature']}` ({f['importance']*100:.1f}%)" for f in ev["views"]["top_features"][:5]))
    st.markdown("- Top features for **Engagement**: " + ", ".join(f"`{f['feature']}` ({f['importance']*100:.1f}%)" for f in ev["engagement"]["top_features"][:5]))
