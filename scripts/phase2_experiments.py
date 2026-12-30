"""Controlled ML Benchmark, Calibration, Ablation & Error-Analysis Suite.

Preserves the existing baseline evaluation (`models/evaluation_report.json`) untouched
and compares candidate model families, residual targets, Duan smearing mean correction,
calibration methods (global conformal vs. volatility-bucket Mondrian vs. direct quantile CQR),
paired bootstrap CIs, feature-group ablations, creator-grouped 5-fold CV, and top-50 errors.

Strictly obeys leakage rules:
- All preprocessors, hyper-choices, smearing factors, and calibration quantiles are fit
  ONLY on chronological train/validation splits (never test).
- Every model is compared on the exact same observations.

Usage:
    python scripts/phase2_experiments.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.calibration import (  # noqa: E402
    apply_conformal_interval,
    evaluate_interval_coverage,
    fit_split_conformal_quantiles,
)
from ml.evaluation import compute_regression_metrics, predict_recent_average_baseline  # noqa: E402
from ml.feature_engineering import (  # noqa: E402
    CATEGORICAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    split_chronological,
)
from utils.config import MODELS_DIR, PROCESSED_DATA_DIR  # noqa: E402

FEATURE_GROUPS: dict[str, list[str]] = {
    "history_counts": ["prior_post_count", "fmt_prior_post_count"],
    "raw_lags": ["lag_1_views", "lag_2_views", "lag_3_views", "lag_1_likes", "lag_1_comments"],
    "rolling_views": [
        "rolling_3_mean_views",
        "rolling_5_mean_views",
        "rolling_5_median_views",
        "rolling_10_median_views",
        "rolling_5_std_views",
    ],
    "format_lags": [
        "fmt_rolling_5_mean_views",
        "fmt_rolling_5_median_views",
        "fmt_rolling_5_mean_engagement",
    ],
    "engagement_history": [
        "lag_1_engagement",
        "lag_1_engagement_rate",
        "rolling_5_mean_engagement",
        "rolling_10_median_engagement",
        "rolling_5_mean_engagement_rate",
    ],
    "stability_momentum": [
        "recent_cv_views",
        "lag1_to_med5_views_ratio",
        "days_since_prev_post",
        "creator_view_trend_slope",
    ],
    "calendar_text": [
        "post_dayofweek",
        "post_month",
        "post_hour",
        "caption_length",
        "hashtag_count",
        "has_question_mark",
    ],
    "categoricals": ["content_category", "content_format"],
}


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], scale: bool = False) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _candidate_specs(random_state: int = 42) -> list[tuple[str, Any, bool, bool]]:
    """Return `(name, estimator, use_residual_target, needs_scaling)` tuples."""
    specs: list[tuple[str, Any, bool, bool]] = [
        (
            "rf_log1p",
            RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
            False,
            False,
        ),
        (
            "extra_trees_log1p",
            ExtraTreesRegressor(n_estimators=350, max_depth=14, min_samples_leaf=3, random_state=random_state, n_jobs=-1),
            False,
            False,
        ),
        (
            "hist_gb_l2_log1p",
            HistGradientBoostingRegressor(loss="squared_error", max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=random_state),
            False,
            False,
        ),
        (
            "hist_gb_l1_log1p",
            HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=random_state),
            False,
            False,
        ),
        (
            "xgboost_log1p",
            XGBRegressor(n_estimators=350, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.5, random_state=random_state, n_jobs=-1, verbosity=0),
            False,
            False,
        ),
        # Residual-learning variants: predict log1p(y) - log1p(rolling_10_median_target)
        (
            "rf_residual",
            RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=4, random_state=random_state, n_jobs=-1),
            True,
            False,
        ),
        (
            "extra_trees_residual",
            ExtraTreesRegressor(n_estimators=350, max_depth=12, min_samples_leaf=4, random_state=random_state, n_jobs=-1),
            True,
            False,
        ),
        (
            "hist_gb_l2_residual",
            HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=18, l2_regularization=2.0, random_state=random_state),
            True,
            False,
        ),
        (
            "hist_gb_l1_residual",
            HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=18, l2_regularization=2.0, random_state=random_state),
            True,
            False,
        ),
        (
            "ridge_residual",
            Ridge(alpha=10.0),
            True,
            True,
        ),
    ]
    try:
        from lightgbm import LGBMRegressor  # type: ignore

        specs.append(
            (
                "lightgbm_log1p",
                LGBMRegressor(n_estimators=350, num_leaves=31, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0, random_state=random_state, n_jobs=-1, verbose=-1),
                False,
                False,
            )
        )
        specs.append(
            (
                "lightgbm_residual",
                LGBMRegressor(n_estimators=250, num_leaves=15, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_samples=20, reg_alpha=0.5, reg_lambda=2.0, random_state=random_state, n_jobs=-1, verbose=-1),
                True,
                False,
            )
        )
    except ImportError:
        pass
    return specs


def _anchor_log(df: pd.DataFrame, target_kind: str, fallback: float) -> np.ndarray:
    col = "rolling_10_median_views" if target_kind == "views" else "rolling_10_median_engagement"
    vals = df[col].fillna(fallback).to_numpy(dtype=float)
    return np.log1p(np.maximum(vals, 0.0))


def _paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "rmse_log1p",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for `metric(A) - metric(B)` (negative = A better)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if metric == "rmse_log1p":
        la = (np.log1p(np.maximum(y_true, 0.0)) - np.log1p(np.maximum(pred_a, 0.0))) ** 2
        lb = (np.log1p(np.maximum(y_true, 0.0)) - np.log1p(np.maximum(pred_b, 0.0))) ** 2
        obs = float(np.sqrt(la.mean()) - np.sqrt(lb.mean()))
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs = np.sqrt(la[idx].mean(axis=1)) - np.sqrt(lb[idx].mean(axis=1))
    elif metric == "mae_log1p":
        la = np.abs(np.log1p(np.maximum(y_true, 0.0)) - np.log1p(np.maximum(pred_a, 0.0)))
        lb = np.abs(np.log1p(np.maximum(y_true, 0.0)) - np.log1p(np.maximum(pred_b, 0.0)))
        obs = float(la.mean() - lb.mean())
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs = la[idx].mean(axis=1) - lb[idx].mean(axis=1)
    else:  # mae
        la = np.abs(y_true - pred_a)
        lb = np.abs(y_true - pred_b)
        obs = float(la.mean() - lb.mean())
        idx = rng.integers(0, n, size=(n_boot, n))
        diffs = la[idx].mean(axis=1) - lb[idx].mean(axis=1)

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "diff": round(obs, 4),
        "ci_low_95": round(float(lo), 4),
        "ci_high_95": round(float(hi), 4),
        "significant_better": bool(hi < 0.0),
        "significant_worse": bool(lo > 0.0),
    }


def _slice_coverage(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    train_creators: set[str],
) -> dict[str, Any]:
    inside = (y_true >= lo) & (y_true <= hi)
    width = hi - lo

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "coverage": round(float(inside[mask].mean()), 4),
            "median_width": round(float(np.median(width[mask])), 1),
        }

    # Seen vs unseen
    cids = test_df["creator_id"].astype(str).to_numpy()
    seen_mask = np.array([c in train_creators for c in cids], dtype=bool)
    by_seen = {"seen": _agg(seen_mask), "unseen": _agg(~seen_mask)}

    # Size terciles based strictly on pre-publication rolling_10_median_views
    med_v = test_df["rolling_10_median_views"].fillna(0.0).to_numpy()
    q33, q66 = np.quantile(med_v, [0.333, 0.667])
    by_size = {
        "small": _agg(med_v <= q33),
        "medium": _agg((med_v > q33) & (med_v <= q66)),
        "large": _agg(med_v > q66),
    }

    # Category
    by_cat: dict[str, Any] = {}
    for cat in sorted(test_df["content_category"].astype(str).unique()):
        by_cat[cat] = _agg((test_df["content_category"].astype(str) == cat).to_numpy())

    return {"by_seen_status": by_seen, "by_creator_size": by_size, "by_category": by_cat}


def _run_target_experiments(
    target_kind: str,
    target_col: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    y_train = np.maximum(train_df[target_col].to_numpy(dtype=float), 0.0)
    y_val = np.maximum(val_df[target_col].to_numpy(dtype=float), 0.0)
    y_test = np.maximum(test_df[target_col].to_numpy(dtype=float), 0.0)
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)
    train_median = float(np.median(y_train))

    anc_train = _anchor_log(train_df, target_kind, train_median)
    anc_val = _anchor_log(val_df, target_kind, train_median)
    anc_test = _anchor_log(test_df, target_kind, train_median)

    X_train = train_df[FEATURE_COLUMNS]
    X_val = val_df[FEATURE_COLUMNS]
    X_test = test_df[FEATURE_COLUMNS]

    train_creators = set(train_df["creator_id"].astype(str).unique())
    recent_avg_test = predict_recent_average_baseline(test_df, target_kind, train_median)

    model_results: dict[str, Any] = {}
    val_preds_log: dict[str, np.ndarray] = {}
    test_preds_log: dict[str, np.ndarray] = {}
    test_preds_pt: dict[str, np.ndarray] = {}

    for name, est, use_res, scale in _candidate_specs():
        pipe = Pipeline([("preprocessor", _make_preprocessor(NUMERIC_FEATURE_COLUMNS, CATEGORICAL_FEATURE_COLUMNS, scale=scale)), ("model", est)])
        target_fit = (y_train_log - anc_train) if use_res else y_train_log

        t0 = time.perf_counter()
        pipe.fit(X_train, target_fit)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vp_raw = pipe.predict(X_val)
        vp_log = np.clip((anc_val + vp_raw) if use_res else vp_raw, 0.0, 20.0)
        tp_raw = pipe.predict(X_test)
        tp_log = np.clip((anc_test + tp_raw) if use_res else tp_raw, 0.0, 20.0)
        inf_ms = (time.perf_counter() - t1) * 1000.0

        vp_pt = np.expm1(vp_log)
        tp_pt = np.expm1(tp_log)

        # Duan smearing factor (strictly computed on validation residuals, clipped safely <= 2.5)
        val_res = np.clip(y_val_log - vp_log, -5.0, 5.0)
        smear = float(np.clip(np.mean(np.exp(val_res)), 1.0, 2.5))
        tp_mean = tp_pt * smear

        val_preds_log[name] = vp_log
        test_preds_log[name] = tp_log
        test_preds_pt[name] = tp_pt

        ratio_median = float(y_test.sum() / max(tp_pt.sum(), 1.0))
        ratio_smear = float(y_test.sum() / max(tp_mean.sum(), 1.0))

        model_results[name] = {
            "use_residual": use_res,
            "fit_ms": round(fit_ms, 1),
            "infer_ms_542rows": round(inf_ms, 2),
            "val": compute_regression_metrics(y_val, vp_pt),
            "test": compute_regression_metrics(y_test, tp_pt),
            "duan_smearing_val": round(smear, 4),
            "sum_actual_over_pred_median": round(ratio_median, 3),
            "sum_actual_over_pred_smeared": round(ratio_smear, 3),
            "test_smeared_mae": round(float(np.mean(np.abs(y_test - tp_mean))), 2),
            "test_smeared_rmse": round(float(np.sqrt(np.mean((y_test - tp_mean) ** 2))), 2),
        }

    # Select best on validation RMSE log1p (and compare against existing baseline rf_log1p)
    best_val_name = min(model_results, key=lambda k: model_results[k]["val"]["rmse_log1p"])
    base_pt = test_preds_pt["rf_log1p"]

    # Simple 50/50 ensemble of top-2 distinct families (RF + best boosted/residual) evaluated strictly on val/test
    sorted_by_val = sorted(model_results.keys(), key=lambda k: model_results[k]["val"]["rmse_log1p"])
    ens_top2_val_log = 0.5 * (val_preds_log[sorted_by_val[0]] + val_preds_log[sorted_by_val[1]])
    ens_top2_test_log = 0.5 * (test_preds_log[sorted_by_val[0]] + test_preds_log[sorted_by_val[1]])
    model_results[f"ensemble_top2({sorted_by_val[0]}+{sorted_by_val[1]})"] = {
        "use_residual": False,
        "fit_ms": 0.0,
        "infer_ms_542rows": 0.0,
        "val": compute_regression_metrics(y_val, np.expm1(ens_top2_val_log)),
        "test": compute_regression_metrics(y_test, np.expm1(ens_top2_test_log)),
        "duan_smearing_val": round(float(np.clip(np.mean(np.exp(np.clip(y_val_log - ens_top2_val_log, -5.0, 5.0))), 1.0, 2.5)), 4),
    }
    test_preds_pt[f"ensemble_top2({sorted_by_val[0]}+{sorted_by_val[1]})"] = np.expm1(ens_top2_test_log)

    # Paired bootstrap CIs vs rf_log1p AND vs recent_average
    bootstrap_vs_rf: dict[str, Any] = {}
    for name, pt in test_preds_pt.items():
        if name == "rf_log1p":
            continue
        bootstrap_vs_rf[name] = {
            "rmse_log1p": _paired_bootstrap_diff(y_test, pt, base_pt, "rmse_log1p"),
            "mae_log1p": _paired_bootstrap_diff(y_test, pt, base_pt, "mae_log1p"),
            "mae": _paired_bootstrap_diff(y_test, pt, base_pt, "mae"),
        }
    bootstrap_rf_vs_recent = {
        "rmse_log1p": _paired_bootstrap_diff(y_test, base_pt, recent_avg_test, "rmse_log1p"),
        "mae_log1p": _paired_bootstrap_diff(y_test, base_pt, recent_avg_test, "mae_log1p"),
        "mae": _paired_bootstrap_diff(y_test, base_pt, recent_avg_test, "mae"),
    }

    # --- Calibration comparison (using best validation model + direct HGB CQR) ---
    vp_best = val_preds_log[best_val_name]
    tp_best = test_preds_log[best_val_name]

    # 1. Global split-conformal
    cal_global = fit_split_conformal_quantiles(y_val_log, vp_best, nominal_coverage=0.80)
    g_pt, g_lo, g_hi = apply_conformal_interval(tp_best, cal_global)
    global_eval = {
        **evaluate_interval_coverage(y_test, g_lo, g_hi, 0.80),
        "slices": _slice_coverage(test_df, y_test, g_lo, g_hi, train_creators),
    }

    # 2. Volatility-bucketed (Mondrian) split-conformal (2 buckets split strictly on VAL median recent_cv_views)
    cv_split = float(val_df["recent_cv_views"].fillna(0.0).median())
    val_hi_vol = (val_df["recent_cv_views"].fillna(0.0) > cv_split).to_numpy()
    test_hi_vol = (test_df["recent_cv_views"].fillna(0.0) > cv_split).to_numpy()
    cal_low_vol = fit_split_conformal_quantiles(y_val_log[~val_hi_vol], vp_best[~val_hi_vol], 0.80)
    cal_high_vol = fit_split_conformal_quantiles(y_val_log[val_hi_vol], vp_best[val_hi_vol], 0.80)
    m_lo = np.zeros_like(g_lo)
    m_hi = np.zeros_like(g_hi)
    _, lo_l, hi_l = apply_conformal_interval(tp_best[~test_hi_vol], cal_low_vol)
    _, lo_h, hi_h = apply_conformal_interval(tp_best[test_hi_vol], cal_high_vol)
    m_lo[~test_hi_vol], m_hi[~test_hi_vol] = lo_l, hi_l
    m_lo[test_hi_vol], m_hi[test_hi_vol] = lo_h, hi_h
    mondrian_eval = {
        "cv_split_val_median": round(cv_split, 4),
        "q_low_bucket": {"q_low_log": round(cal_low_vol["q_low_log"], 3), "q_high_log": round(cal_low_vol["q_high_log"], 3)},
        "q_high_bucket": {"q_low_log": round(cal_high_vol["q_low_log"], 3), "q_high_log": round(cal_high_vol["q_high_log"], 3)},
        **evaluate_interval_coverage(y_test, m_lo, m_hi, 0.80),
        "slices": _slice_coverage(test_df, y_test, m_lo, m_hi, train_creators),
    }

    # 3. Direct P10 / P50 / P90 Conformalised Quantile Regression (HistGradientBoostingRegressor)
    q_pipes = {}
    for alpha, qlabel in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
        qp = Pipeline(
            [
                ("preprocessor", _make_preprocessor(NUMERIC_FEATURE_COLUMNS, CATEGORICAL_FEATURE_COLUMNS, scale=False)),
                ("model", HistGradientBoostingRegressor(loss="quantile", quantile=alpha, max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=42)),
            ]
        )
        qp.fit(X_train, y_train_log)
        q_pipes[qlabel] = qp
    v_q10, v_q50, v_q90 = q_pipes["p10"].predict(X_val), q_pipes["p50"].predict(X_val), q_pipes["p90"].predict(X_val)
    t_q10, t_q50, t_q90 = q_pipes["p10"].predict(X_test), q_pipes["p50"].predict(X_test), q_pipes["p90"].predict(X_test)
    # CQR adjustment computed strictly on validation residuals
    scores = np.maximum(v_q10 - y_val_log, y_val_log - v_q90)
    n_v = len(scores)
    cqr_q = float(np.quantile(scores, min(1.0, (0.80 * (n_v + 1)) / n_v)))
    cqr_lo = np.expm1(np.clip(np.minimum(t_q10 - cqr_q, t_q50), 0.0, 20.0))
    cqr_hi = np.expm1(np.clip(np.maximum(t_q90 + cqr_q, t_q50), 0.0, 20.0))
    cqr_eval = {
        "cqr_shift_log": round(cqr_q, 4),
        "p50_metrics": compute_regression_metrics(y_test, np.expm1(np.clip(t_q50, 0.0, 20.0))),
        **evaluate_interval_coverage(y_test, cqr_lo, cqr_hi, 0.80),
        "slices": _slice_coverage(test_df, y_test, cqr_lo, cqr_hi, train_creators),
    }

    # --- Feature-group ablation (drop one group at a time on baseline RF) ---
    base_val_rmse = model_results["rf_log1p"]["val"]["rmse_log1p"]
    base_test_rmse = model_results["rf_log1p"]["test"]["rmse_log1p"]
    ablation: list[dict[str, Any]] = []
    for gname, gcols in FEATURE_GROUPS.items():
        keep_num = [c for c in NUMERIC_FEATURE_COLUMNS if c not in gcols]
        keep_cat = [c for c in CATEGORICAL_FEATURE_COLUMNS if c not in gcols]
        pipe_ab = Pipeline(
            [
                ("preprocessor", _make_preprocessor(keep_num, keep_cat, scale=False)),
                ("model", RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)),
            ]
        )
        pipe_ab.fit(train_df[keep_num + keep_cat], y_train_log)
        v_r = compute_regression_metrics(y_val, np.expm1(np.clip(pipe_ab.predict(val_df[keep_num + keep_cat]), 0.0, 20.0)))
        t_r = compute_regression_metrics(y_test, np.expm1(np.clip(pipe_ab.predict(test_df[keep_num + keep_cat]), 0.0, 20.0)))
        ablation.append(
            {
                "dropped_group": gname,
                "n_cols_dropped": len(gcols),
                "val_rmse_log1p": v_r["rmse_log1p"],
                "val_delta_rmse_log1p": round(v_r["rmse_log1p"] - base_val_rmse, 4),
                "test_rmse_log1p": t_r["rmse_log1p"],
                "test_delta_rmse_log1p": round(t_r["rmse_log1p"] - base_test_rmse, 4),
            }
        )
    ablation.sort(key=lambda r: r["val_delta_rmse_log1p"], reverse=True)

    # --- Creator-grouped 5-fold CV (unseen-creator generalisation on train+val) ---
    tv_df = pd.concat([train_df, val_df], ignore_index=True)
    y_tv = np.maximum(tv_df[target_col].to_numpy(dtype=float), 0.0)
    y_tv_log = np.log1p(y_tv)
    gkf = GroupKFold(n_splits=5)
    group_cv: dict[str, dict[str, float]] = {}
    for g_model_name, g_est in (
        ("rf_log1p", RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ("extra_trees_log1p", ExtraTreesRegressor(n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ("hist_gb_l2_log1p", HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=42)),
    ):
        rmses, maes, r2s = [], [], []
        for tr_i, va_i in gkf.split(tv_df, y_tv_log, groups=tv_df["creator_id"]):
            gp = Pipeline([("preprocessor", _make_preprocessor(NUMERIC_FEATURE_COLUMNS, CATEGORICAL_FEATURE_COLUMNS)), ("model", g_est)])
            gp.fit(tv_df.iloc[tr_i][FEATURE_COLUMNS], y_tv_log[tr_i])
            pr = np.expm1(np.clip(gp.predict(tv_df.iloc[va_i][FEATURE_COLUMNS]), 0.0, 20.0))
            m = compute_regression_metrics(y_tv[va_i], pr)
            rmses.append(m["rmse_log1p"])
            maes.append(m["mae_log1p"])
            r2s.append(m["r2"])
        group_cv[g_model_name] = {
            "mean_rmse_log1p": round(float(np.mean(rmses)), 4),
            "std_rmse_log1p": round(float(np.std(rmses)), 4),
            "mean_mae_log1p": round(float(np.mean(maes)), 4),
            "mean_r2": round(float(np.mean(r2s)), 4),
        }

    # --- Top-50 error analysis on baseline RF ---
    err_df = test_df[["creator_id", "post_date", "content_category", "content_format", "prior_post_count", "recent_cv_views"]].copy()
    err_df["actual"] = np.round(y_test, 1)
    err_df["predicted"] = np.round(base_pt, 1)
    err_df["abs_error"] = np.abs(y_test - base_pt)
    err_df["log_error"] = np.log1p(y_test) - np.log1p(np.maximum(base_pt, 0.0))
    err_df["abs_log_error"] = np.abs(err_df["log_error"])
    err_df["inside_global_80"] = (y_test >= g_lo) & (y_test <= g_hi)
    top50 = err_df.sort_values("abs_error", ascending=False).head(50)
    top50.to_csv(MODELS_DIR / f"top50_errors_{target_kind}.csv", index=False)

    top50_summary = {
        "share_of_total_abs_error_pct": round(float(top50["abs_error"].sum() / max(err_df["abs_error"].sum(), 1.0) * 100.0), 1),
        "share_of_total_sse_pct": round(float((top50["abs_error"] ** 2).sum() / max((err_df["abs_error"] ** 2).sum(), 1.0) * 100.0), 1),
        "under_predictions": int((top50["log_error"] > 0).sum()),
        "over_predictions": int((top50["log_error"] < 0).sum()),
        "by_category": top50["content_category"].value_counts().to_dict(),
        "top_creators": top50["creator_id"].value_counts().head(8).to_dict(),
        "by_format": top50["content_format"].value_counts().to_dict(),
    }

    return {
        "best_on_val": best_val_name,
        "models": model_results,
        "bootstrap_vs_rf_log1p": bootstrap_vs_rf,
        "bootstrap_rf_vs_recent_avg": bootstrap_rf_vs_recent,
        "calibration_comparison": {
            "global_conformal": global_eval,
            "mondrian_volatility_conformal": mondrian_eval,
            "cqr_hgb_quantiles": cqr_eval,
        },
        "feature_ablation": ablation,
        "creator_grouped_5fold_cv": group_cv,
        "top50_errors_summary": top50_summary,
    }


def main() -> None:
    features_path = PROCESSED_DATA_DIR / "posts_features.csv"
    df = pd.read_csv(features_path)
    train_df, val_df, test_df, split_info = split_chronological(df, require_prior_post=True)

    baseline_path = MODELS_DIR / "evaluation_report.json"
    baseline_snapshot = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}

    print(f"Running controlled experiments on train={len(train_df)}, val={len(val_df)}, test={len(test_df)} ...")
    views_exp = _run_target_experiments("views", "target_views", train_df, val_df, test_df)
    eng_exp = _run_target_experiments("engagement", "target_engagement", train_df, val_df, test_df)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_model_version": baseline_snapshot.get("model_version", "unknown"),
        "split_info": split_info,
        "views": views_exp,
        "engagement": eng_exp,
    }
    out_path = MODELS_DIR / "experiment_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    for target, exp in (("VIEWS", views_exp), ("ENGAGEMENT", eng_exp)):
        print(f"\n=== {target} (best on val: {exp['best_on_val']}) ===")
        print(f"{'Model':<28} {'ValRMSE_log':>11} {'TestRMSE_log':>12} {'TestMAE':>11} {'TestR2':>7} {'Fit_ms':>7} {'RatioMed':>8} {'RatioSmr':>8}")
        for mname, mr in sorted(exp["models"].items(), key=lambda x: x[1]["val"]["rmse_log1p"]):
            print(
                f"{mname:<28} {mr['val']['rmse_log1p']:>11.4f} {mr['test']['rmse_log1p']:>12.4f} "
                f"{mr['test']['mae']:>11,.0f} {mr['test']['r2']:>7.4f} {mr['fit_ms']:>7.0f} "
                f"{mr.get('sum_actual_over_pred_median', 0):>8.2f} {mr.get('sum_actual_over_pred_smeared', 0):>8.2f}"
            )
        print("  Calibration (80% target):")
        for cname, cr in exp["calibration_comparison"].items():
            beauty = cr["slices"]["by_category"].get("beauty", {}).get("coverage", "n/a")
            skin = cr["slices"]["by_category"].get("skincare", {}).get("coverage", "n/a")
            print(
                f"    {cname:<30} cov={cr['empirical_coverage']*100:.1f}% "
                f"medW={cr['median_interval_width']:,.0f} beauty={beauty} skincare={skin}"
            )
        print("  Creator-grouped 5-fold CV (train+val):")
        for gname, gr in exp["creator_grouped_5fold_cv"].items():
            print(f"    {gname:<22} rmse_log={gr['mean_rmse_log1p']:.4f}±{gr['std_rmse_log1p']:.4f} r2={gr['mean_r2']:.4f}")
        print("  Paired Bootstrap vs rf_log1p (rmse_log1p):")
        for bname, br in exp["bootstrap_vs_rf_log1p"].items():
            d = br["rmse_log1p"]
            flag = " [SIG BETTER]" if d["significant_better"] else " [SIG WORSE]" if d["significant_worse"] else ""
            print(f"    {bname:<28} diff={d['diff']:+.4f} [{d['ci_low_95']:+.4f}, {d['ci_high_95']:+.4f}]{flag}")
        print("  Top-3 most important feature groups (drop causes biggest val RMSE increase):")
        for ab in exp["feature_ablation"][:3]:
            print(f"    -{ab['dropped_group']:<20} val_delta={ab['val_delta_rmse_log1p']:+.4f} test_delta={ab['test_delta_rmse_log1p']:+.4f}")


if __name__ == "__main__":
    main()
