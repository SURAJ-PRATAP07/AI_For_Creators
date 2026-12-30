"""Prediction interval calibration using split-conformal quantiles on validation residuals.

Supports:
1. Asymmetric global split-conformal calibration in `log1p` space (legacy default).
2. Mondrian volatility-bucketed split-conformal calibration (2 buckets split strictly
   on the validation median of `recent_cv_views`), which produces tighter intervals for
   steady creators and wider, better-covered intervals for volatile creators.

All calibration quantiles and bucket thresholds are computed strictly on the
**validation set** (never the test set). When mapped back with `expm1`, intervals
remain strictly non-negative and naturally scale with creator reach.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_split_conformal_quantiles(
    y_val_log: np.ndarray,
    y_pred_val_log: np.ndarray,
    nominal_coverage: float = 0.80,
) -> dict[str, Any]:
    """Fit asymmetric split-conformal residual quantiles on validation data."""
    y_val = np.asarray(y_val_log, dtype=float)
    y_pred = np.asarray(y_pred_val_log, dtype=float)
    if len(y_val) < 10:
        raise ValueError(f"Need at least 10 validation rows for calibration, got {len(y_val)}.")

    residuals = y_val - y_pred
    alpha = 1.0 - nominal_coverage
    n = len(residuals)

    # Asymmetric quantiles with finite-sample conformal conservatism.
    lo_level = max(0.0, (alpha / 2.0) * ((n + 1) / n) - (1.0 / n))
    hi_level = min(1.0, (1.0 - alpha / 2.0) * ((n + 1) / n))

    q_low = float(np.quantile(residuals, lo_level))
    q_high = float(np.quantile(residuals, hi_level))

    # Also compute symmetric absolute-residual conformal radius for reference.
    abs_res = np.abs(residuals)
    sym_level = min(1.0, ((1.0 - alpha) * (n + 1)) / n)
    q_abs = float(np.quantile(abs_res, sym_level))

    return {
        "nominal_coverage": float(nominal_coverage),
        "method": "asymmetric_split_conformal_log1p",
        "q_low_log": q_low,
        "q_high_log": q_high,
        "q_abs_symmetric_log": q_abs,
        "val_residual_count": int(n),
    }


def fit_mondrian_conformal_quantiles(
    y_val_log: np.ndarray,
    y_pred_val_log: np.ndarray,
    val_volatility: np.ndarray,
    nominal_coverage: float = 0.80,
    min_bucket_size: int = 20,
) -> dict[str, Any]:
    """Fit 2-bucket Mondrian split-conformal quantiles split on validation median volatility.

    Falls back cleanly to global asymmetric split-conformal if either bucket has fewer
    than `min_bucket_size` observations.
    """
    global_cal = fit_split_conformal_quantiles(y_val_log, y_pred_val_log, nominal_coverage)
    y_val = np.asarray(y_val_log, dtype=float)
    y_pred = np.asarray(y_pred_val_log, dtype=float)
    vol = np.nan_to_num(np.asarray(val_volatility, dtype=float), nan=0.0)

    threshold = float(np.median(vol))
    hi_mask = vol > threshold
    lo_mask = ~hi_mask

    if int(lo_mask.sum()) < min_bucket_size or int(hi_mask.sum()) < min_bucket_size:
        return global_cal

    low_cal = fit_split_conformal_quantiles(y_val[lo_mask], y_pred[lo_mask], nominal_coverage)
    high_cal = fit_split_conformal_quantiles(y_val[hi_mask], y_pred[hi_mask], nominal_coverage)

    return {
        "nominal_coverage": float(nominal_coverage),
        "method": "mondrian_volatility_split_conformal_log1p",
        "volatility_feature": "recent_cv_views",
        "volatility_threshold": threshold,
        "q_low_log": global_cal["q_low_log"],
        "q_high_log": global_cal["q_high_log"],
        "q_abs_symmetric_log": global_cal["q_abs_symmetric_log"],
        "val_residual_count": int(len(y_val)),
        "low_volatility_bucket": {
            "q_low_log": low_cal["q_low_log"],
            "q_high_log": low_cal["q_high_log"],
            "val_residual_count": int(lo_mask.sum()),
        },
        "high_volatility_bucket": {
            "q_low_log": high_cal["q_low_log"],
            "q_high_log": high_cal["q_high_log"],
            "val_residual_count": int(hi_mask.sum()),
        },
    }


def apply_conformal_interval(
    y_pred_log: np.ndarray,
    calibration: dict[str, Any],
    volatility: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(point, low, high)` predictions in original non-negative scale."""
    y_pred_log = np.asarray(y_pred_log, dtype=float)

    if (
        calibration.get("method") == "mondrian_volatility_split_conformal_log1p"
        and volatility is not None
        and "low_volatility_bucket" in calibration
        and "high_volatility_bucket" in calibration
    ):
        vol = np.nan_to_num(np.asarray(volatility, dtype=float), nan=0.0)
        thr = float(calibration["volatility_threshold"])
        hi_mask = vol > thr
        q_low_arr = np.where(
            hi_mask,
            float(calibration["high_volatility_bucket"]["q_low_log"]),
            float(calibration["low_volatility_bucket"]["q_low_log"]),
        )
        q_high_arr = np.where(
            hi_mask,
            float(calibration["high_volatility_bucket"]["q_high_log"]),
            float(calibration["low_volatility_bucket"]["q_high_log"]),
        )
    else:
        q_low_arr = np.full_like(y_pred_log, float(calibration["q_low_log"]), dtype=float)
        q_high_arr = np.full_like(y_pred_log, float(calibration["q_high_log"]), dtype=float)

    # Clip log values safely before expm1 to avoid overflow on extreme outliers.
    point_log = np.clip(y_pred_log, 0.0, 20.0)
    low_log = np.clip(np.minimum(y_pred_log + q_low_arr, point_log), 0.0, 20.0)
    high_log = np.clip(np.maximum(y_pred_log + q_high_arr, point_log), 0.0, 20.0)

    point = np.expm1(point_log)
    low = np.expm1(low_log)
    high = np.expm1(high_log)
    return point, low, high


def evaluate_interval_coverage(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    nominal_coverage: float = 0.80,
) -> dict[str, float]:
    """Measure exact empirical coverage and interval width metrics on test data."""
    yt = np.asarray(y_true, dtype=float)
    yl = np.asarray(y_low, dtype=float)
    yh = np.asarray(y_high, dtype=float)

    inside = (yt >= yl) & (yt <= yh)
    widths = yh - yl
    below = yt < yl
    above = yt > yh
    coverage = float(np.mean(inside))

    return {
        "nominal_coverage": float(nominal_coverage),
        "empirical_coverage": coverage,
        "calibration_error": float(coverage - nominal_coverage),
        "pct_below_lower": float(np.mean(below)),
        "pct_above_upper": float(np.mean(above)),
        "mean_interval_width": float(np.mean(widths)),
        "median_interval_width": float(np.median(widths)),
        "n_observations": int(len(yt)),
    }


def evaluate_slice_coverage(
    meta_df: Any,
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    train_creators: set[str],
) -> dict[str, Any]:
    """Audit 80% PI coverage across seen/unseen creators, size terciles, and categories."""
    yt = np.asarray(y_true, dtype=float)
    yl = np.asarray(y_low, dtype=float)
    yh = np.asarray(y_high, dtype=float)
    inside = (yt >= yl) & (yt <= yh)
    width = yh - yl

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "coverage": round(float(inside[mask].mean()), 4),
            "median_width": round(float(np.median(width[mask])), 1),
        }

    cids = meta_df["creator_id"].astype(str).to_numpy()
    seen_mask = np.array([c in train_creators for c in cids], dtype=bool)
    by_seen = {"seen": _agg(seen_mask), "unseen": _agg(~seen_mask)}

    med_v = meta_df["rolling_10_median_views"].fillna(0.0).to_numpy(dtype=float)
    q33, q66 = np.quantile(med_v, [0.333, 0.667])
    by_size = {
        "small": _agg(med_v <= q33),
        "medium": _agg((med_v > q33) & (med_v <= q66)),
        "large": _agg(med_v > q66),
    }

    by_category: dict[str, Any] = {}
    for cat in sorted(meta_df["content_category"].astype(str).unique()):
        by_category[cat] = _agg((meta_df["content_category"].astype(str) == cat).to_numpy())

    return {
        "by_seen_status": by_seen,
        "by_creator_size": by_size,
        "by_category": by_category,
    }