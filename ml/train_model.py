"""Offline training, comparison, calibration, and persistence for Influencer Intel.

Follows strict leakage-prevention rules from `PROJECT_GUIDE.md`:
- Chronological train / val / test split only (no random K-fold shuffling).
- Preprocessing pipelines (`SimpleImputer`, `OneHotEncoder`) fit ONLY on train.
- Candidate models (`RandomForest`, `HistGradientBoosting L1`, `RF+HGB_L1 Ensemble`,
  `XGBoost`, optional `LightGBM`) compared strictly on chronological validation set.
- Mondrian volatility-bucketed split-conformal 80% prediction intervals (P10–P90)
  calibrated ONLY on validation residuals (automatic fallback to global conformal
  for tiny fixtures).
- Training-set feature P01–P99 ranges stored for lightweight shift/OOD detection.
- Strictly unseen chronological test set evaluated once at the end.
- Baseline A (creator recent average) and optional Baseline B (LLM) compared fairly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ml.calibration import (
    apply_conformal_interval,
    evaluate_interval_coverage,
    evaluate_slice_coverage,
    fit_mondrian_conformal_quantiles,
)
from ml.evaluation import (
    compute_regression_metrics,
    evaluate_llm_baseline,
    predict_recent_average_baseline,
)
from ml.feature_engineering import (
    CATEGORICAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    split_chronological,
)
from utils.config import MODELS_DIR, ensure_project_dirs
from utils.validation import validate_no_forbidden_features


def _build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn preprocessing transformer (fit strictly on train)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURE_COLUMNS),
            ("cat", categorical_pipe, CATEGORICAL_FEATURE_COLUMNS),
        ],
        remainder="drop",
    )


def _candidate_estimators(random_state: int = 42) -> dict[str, Any]:
    """Return candidate tree regressors trained on `log1p(target)`.

    All core candidates (`random_forest`, `hist_gb_l1`, `rf_hgb_l1_ensemble`, `xgboost`)
    are pure scikit-learn / wheel-friendly across Python 3.10–3.14.
    """
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    hgb_l1 = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=250,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=random_state,
    )
    rf_hgb_ens = VotingRegressor(
        estimators=[
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "hgb_l1",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=250,
                    learning_rate=0.04,
                    max_leaf_nodes=15,
                    min_samples_leaf=15,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )

    estimators: dict[str, Any] = {
        "random_forest": rf,
        "hist_gb_l1": hgb_l1,
        "rf_hgb_l1_ensemble": rf_hgb_ens,
        "xgboost": XGBRegressor(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        ),
    }

    try:
        from lightgbm import LGBMRegressor  # type: ignore

        estimators["lightgbm"] = LGBMRegressor(
            n_estimators=350,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    return estimators


def _extract_top_feature_importances(pipeline: Pipeline, top_n: int = 12) -> list[dict[str, float]]:
    """Extract readable feature importances from a fitted sklearn Pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    imp_source = model
    if isinstance(model, VotingRegressor):
        # Use the Random Forest component for readable Gini importances.
        rf_member = model.named_estimators_.get("rf")
        if rf_member is not None and hasattr(rf_member, "feature_importances_"):
            imp_source = rf_member
    if not hasattr(imp_source, "feature_importances_"):
        return []
    raw_names = list(pre.get_feature_names_out())
    importances = np.asarray(imp_source.feature_importances_, dtype=float)
    total = float(importances.sum()) or 1.0
    pairs = [
        {"feature": name.replace("num__", "").replace("cat__", ""), "importance": round(float(val / total), 4)}
        for name, val in zip(raw_names, importances)
    ]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    return pairs[:top_n]


def _compute_training_feature_ranges(train_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Store P01/P99 bounds for key pre-publication scale/volatility features (shift check)."""
    key_cols = [
        "rolling_10_median_views",
        "rolling_5_median_views",
        "rolling_10_median_engagement",
        "rolling_5_mean_engagement_rate",
        "recent_cv_views",
        "lag1_to_med5_views_ratio",
        "days_since_prev_post",
    ]
    ranges: dict[str, dict[str, float]] = {}
    for col in key_cols:
        if col not in train_df.columns:
            continue
        vals = train_df[col].dropna().to_numpy(dtype=float)
        if len(vals) < 10:
            continue
        ranges[col] = {
            "p01": round(float(np.quantile(vals, 0.01)), 4),
            "p50": round(float(np.quantile(vals, 0.50)), 4),
            "p99": round(float(np.quantile(vals, 0.99)), 4),
        }
    return ranges


def _train_and_select_for_target(
    target_kind: str,
    target_col: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    run_llm_baseline: bool = False,
) -> dict[str, Any]:
    """Train all candidates for one target, pick best on validation, calibrate, and test."""
    X_train = train_df[FEATURE_COLUMNS]
    X_val = val_df[FEATURE_COLUMNS]
    X_test = test_df[FEATURE_COLUMNS]

    y_train = np.maximum(train_df[target_col].to_numpy(dtype=float), 0.0)
    y_val = np.maximum(val_df[target_col].to_numpy(dtype=float), 0.0)
    y_test = np.maximum(test_df[target_col].to_numpy(dtype=float), 0.0)

    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)
    val_vol = val_df["recent_cv_views"].fillna(0.0).to_numpy(dtype=float)
    test_vol = test_df["recent_cv_views"].fillna(0.0).to_numpy(dtype=float)

    train_median = float(np.median(y_train))

    val_candidates: dict[str, dict[str, Any]] = {}
    fitted_pipes: dict[str, Pipeline] = {}

    for name, estimator in _candidate_estimators().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train_log)
        val_pred_log = np.clip(pipe.predict(X_val), 0.0, 20.0)
        val_pred = np.expm1(val_pred_log)
        val_metrics = compute_regression_metrics(y_val, val_pred)
        val_candidates[name] = val_metrics
        fitted_pipes[name] = pipe

    # Select winning model strictly on chronological VALIDATION RMSE in log1p space.
    best_name = min(val_candidates, key=lambda k: val_candidates[k]["rmse_log1p"])
    best_pipe = fitted_pipes[best_name]

    # Calibrate 80% Mondrian volatility-bucketed split-conformal intervals strictly on VALIDATION.
    val_pred_log_best = best_pipe.predict(X_val)
    calibration = fit_mondrian_conformal_quantiles(
        y_val_log, val_pred_log_best, val_vol, nominal_coverage=0.80
    )

    # Also compute test metrics for all candidates for transparent reporting.
    test_model_comparison: dict[str, dict[str, float]] = {}
    for name, pipe in fitted_pipes.items():
        tp_log = np.clip(pipe.predict(X_test), 0.0, 20.0)
        test_model_comparison[name] = compute_regression_metrics(y_test, np.expm1(tp_log))

    # Final unseen chronological TEST evaluation for selected model + interval calibration.
    test_pred_log = best_pipe.predict(X_test)
    t_pt, t_lo, t_hi = apply_conformal_interval(test_pred_log, calibration, volatility=test_vol)
    test_metrics = compute_regression_metrics(y_test, t_pt)
    interval_eval = evaluate_interval_coverage(y_test, t_lo, t_hi, nominal_coverage=0.80)

    # Baseline A: creator's recent historical average (strictly pre-publication).
    base_avg_val = predict_recent_average_baseline(val_df, target_kind, train_median)
    base_avg_test = predict_recent_average_baseline(test_df, target_kind, train_median)
    baseline_avg_metrics = {
        "val": compute_regression_metrics(y_val, base_avg_val),
        "test": compute_regression_metrics(y_test, base_avg_test),
    }

    mae_improvement_pct = (
        (baseline_avg_metrics["test"]["mae"] - test_metrics["mae"])
        / max(baseline_avg_metrics["test"]["mae"], 1e-9)
        * 100.0
    )
    rmse_log_improvement_pct = (
        (baseline_avg_metrics["test"]["rmse_log1p"] - test_metrics["rmse_log1p"])
        / max(baseline_avg_metrics["test"]["rmse_log1p"], 1e-9)
        * 100.0
    )

    # Exact binomial 95% margin of error around empirical 80% PI coverage.
    p_cov = float(interval_eval["empirical_coverage"])
    n_cov = max(int(interval_eval["n_observations"]), 1)
    interval_eval["binomial_95_margin"] = round(float(1.96 * np.sqrt(p_cov * (1.0 - p_cov) / n_cov)), 4)

    # Median-vs-mean total reach check (Jensen's inequality audit — never silently smeared!).
    total_actual_over_pred = float(y_test.sum() / max(t_pt.sum(), 1.0))

    # Seen vs. Unseen creator generalisation breakdown + slice coverage (audit only).
    train_creators = set(train_df["creator_id"].astype(str).unique())
    test_creator_ids = test_df["creator_id"].astype(str).to_numpy()
    seen_mask = np.array([cid in train_creators for cid in test_creator_ids], dtype=bool)
    unseen_mask = ~seen_mask
    generalisation = {
        "seen_creators_count": int(len({c for c in test_creator_ids if c in train_creators})),
        "unseen_creators_count": int(len({c for c in test_creator_ids if c not in train_creators})),
        "seen_post_metrics": compute_regression_metrics(y_test[seen_mask], t_pt[seen_mask]) if seen_mask.any() else None,
        "unseen_post_metrics": compute_regression_metrics(y_test[unseen_mask], t_pt[unseen_mask]) if unseen_mask.any() else None,
    }
    slice_coverage = evaluate_slice_coverage(test_df, y_test, t_lo, t_hi, train_creators)

    llm_baseline: dict[str, Any] | None = None
    llm_preds_df: pd.DataFrame | None = None
    if target_kind == "views" and run_llm_baseline:
        llm_baseline = evaluate_llm_baseline(test_df, y_test, max_samples=50)
        if llm_baseline.get("status") == "executed" and llm_baseline.get("valid_positions"):
            idxs = np.asarray(llm_baseline.pop("valid_positions"), dtype=int)
            llm_vals = np.asarray(llm_baseline.pop("valid_preds"), dtype=float)
            llm_baseline["trained_model_metrics_same_subset"] = compute_regression_metrics(
                y_test[idxs], t_pt[idxs]
            )
            llm_baseline["recent_avg_metrics_same_subset"] = compute_regression_metrics(
                y_test[idxs], base_avg_test[idxs]
            )
            llm_preds_df = pd.DataFrame(
                {
                    "creator_id": test_df.iloc[idxs]["creator_id"].values,
                    "post_date": pd.to_datetime(test_df.iloc[idxs]["post_date"], utc=True).astype(str).values,
                    "actual_views": np.round(y_test[idxs], 1),
                    "ml_pred_views": np.round(t_pt[idxs], 1),
                    "llm_pred_views": np.round(llm_vals, 1),
                    "recent_avg_views": np.round(base_avg_test[idxs], 1),
                }
            )
    elif target_kind == "views":
        llm_baseline = {
            "status": "skipped",
            "reason": "Run with --run-llm-baseline (and LLM API key in `.env`) to execute Baseline B.",
            "n_samples": 0,
        }

    sample_preds = pd.DataFrame(
        {
            "creator_id": test_df["creator_id"].values,
            "post_date": pd.to_datetime(test_df["post_date"], utc=True).astype(str).values,
            "content_category": test_df["content_category"].values,
            "actual": np.round(y_test, 1),
            "predicted": np.round(t_pt, 1),
            "low_80": np.round(t_lo, 1),
            "high_80": np.round(t_hi, 1),
            "baseline_recent_avg": np.round(base_avg_test, 1),
        }
    )

    return {
        "best_model_name": best_name,
        "best_pipeline": best_pipe,
        "calibration": calibration,
        "val_candidates": val_candidates,
        "test_candidates": test_model_comparison,
        "test_metrics": test_metrics,
        "interval_coverage": interval_eval,
        "slice_coverage": slice_coverage,
        "sum_actual_over_pred_p50": round(total_actual_over_pred, 3),
        "generalisation": generalisation,
        "baseline_recent_average": baseline_avg_metrics,
        "improvement_vs_recent_avg_pct": {
            "test_mae_pct": round(float(mae_improvement_pct), 2),
            "test_rmse_log1p_pct": round(float(rmse_log_improvement_pct), 2),
        },
        "baseline_llm": llm_baseline,
        "llm_predictions_df": llm_preds_df,
        "top_features": _extract_top_feature_importances(best_pipe, top_n=12),
        "test_predictions_df": sample_preds,
    }


def train_influencer_intel(
    features_df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
    run_llm_baseline: bool = False,
) -> dict[str, Any]:
    """Train, select, calibrate, evaluate, and save both views & engagement models."""
    validate_no_forbidden_features(FEATURE_COLUMNS)
    ensure_project_dirs()
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, split_info = split_chronological(features_df, require_prior_post=True)

    views_res = _train_and_select_for_target(
        target_kind="views",
        target_col="target_views",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        run_llm_baseline=run_llm_baseline,
    )
    eng_res = _train_and_select_for_target(
        target_kind="engagement",
        target_col="target_engagement",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        run_llm_baseline=False,
    )

    # Preserve existing Gemini Baseline B report when retraining without re-calling LLM API.
    if not run_llm_baseline:
        prev_eval_path = models_dir / "evaluation_report.json"
        if not prev_eval_path.exists():
            prev_eval_path = models_dir / "baseline_snapshot.json"
        if prev_eval_path.exists():
            try:
                prev_eval = json.loads(prev_eval_path.read_text(encoding="utf-8"))
                prev_llm = prev_eval.get("views", {}).get("baseline_llm")
                if prev_llm and prev_llm.get("status") == "executed":
                    llm_csv = models_dir / "baseline_llm_predictions.csv"
                    if llm_csv.exists():
                        llm_df = pd.read_csv(llm_csv)
                        v_pred_df = views_res["test_predictions_df"].copy()
                        v_pred_df["actual_round"] = np.round(v_pred_df["actual"].astype(float), 1)
                        llm_df["actual_round"] = np.round(llm_df["actual_views"].astype(float), 1)
                        merged = llm_df.merge(
                            v_pred_df[["creator_id", "post_date", "actual_round", "predicted"]],
                            on=["creator_id", "post_date", "actual_round"],
                            how="inner",
                        )
                        if len(merged) == len(llm_df):
                            views_res["baseline_llm"] = {
                                **prev_llm,
                                "trained_model_metrics_same_subset": compute_regression_metrics(
                                    merged["actual_views"].to_numpy(dtype=float),
                                    merged["predicted"].to_numpy(dtype=float),
                                ),
                            }
                            merged["ml_pred_views"] = merged["predicted"]
                            merged.drop(columns=["predicted", "actual_round"]).to_csv(llm_csv, index=False)
            except Exception:
                pass

    model_version = datetime.now(timezone.utc).strftime("intel-%Y%m%d-%H%M")
    joblib.dump(views_res["best_pipeline"], models_dir / "views_model.joblib")
    joblib.dump(eng_res["best_pipeline"], models_dir / "engagement_model.joblib")

    views_res["test_predictions_df"].to_csv(models_dir / "test_predictions_views.csv", index=False)
    eng_res["test_predictions_df"].to_csv(models_dir / "test_predictions_engagement.csv", index=False)
    if views_res.get("llm_predictions_df") is not None:
        views_res["llm_predictions_df"].to_csv(models_dir / "baseline_llm_predictions.csv", index=False)

    metadata = {
        "model_version": model_version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
        "selected_models": {
            "views": views_res["best_model_name"],
            "engagement": eng_res["best_model_name"],
        },
        "target_transform": "log1p / expm1 (median / P50 estimate)",
        "split_info": split_info,
        "calibration": {
            "views": views_res["calibration"],
            "engagement": eng_res["calibration"],
        },
        "feature_ranges": _compute_training_feature_ranges(train_df),
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    evaluation_report = {
        "model_version": model_version,
        "trained_at_utc": metadata["trained_at_utc"],
        "split_info": split_info,
        "views": {
            "selected_model": views_res["best_model_name"],
            "val_candidates": views_res["val_candidates"],
            "test_candidates": views_res["test_candidates"],
            "test_metrics": views_res["test_metrics"],
            "interval_coverage": views_res["interval_coverage"],
            "slice_coverage": views_res["slice_coverage"],
            "sum_actual_over_pred_p50": views_res["sum_actual_over_pred_p50"],
            "generalisation": views_res["generalisation"],
            "baseline_recent_average": views_res["baseline_recent_average"],
            "improvement_vs_recent_avg_pct": views_res["improvement_vs_recent_avg_pct"],
            "baseline_llm": views_res["baseline_llm"],
            "top_features": views_res["top_features"],
        },
        "engagement": {
            "selected_model": eng_res["best_model_name"],
            "val_candidates": eng_res["val_candidates"],
            "test_candidates": eng_res["test_candidates"],
            "test_metrics": eng_res["test_metrics"],
            "interval_coverage": eng_res["interval_coverage"],
            "slice_coverage": eng_res["slice_coverage"],
            "sum_actual_over_pred_p50": eng_res["sum_actual_over_pred_p50"],
            "generalisation": eng_res["generalisation"],
            "baseline_recent_average": eng_res["baseline_recent_average"],
            "improvement_vs_recent_avg_pct": eng_res["improvement_vs_recent_avg_pct"],
            "top_features": eng_res["top_features"],
        },
        "limitations": [
            "`follower_count` is a collection-time subscriber snapshot rather than historical per-post count.",
            "Public YouTube Data API v3 omits shares, so engagement = likes + comments.",
            "Point estimates represent typical-post (P50 / median) outcomes via expm1(log1p); naive Duan smearing over-corrects on viral tails, so total actual reach can exceed summed P50 estimates during viral weeks.",
            "Model predictions reflect organic historical uploads; paid/sponsored integrations may differ.",
        ],
    }
    (models_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation_report, indent=2), encoding="utf-8"
    )

    return evaluation_report