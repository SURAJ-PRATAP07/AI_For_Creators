"""Prediction interval calibration using split-conformal quantiles on validation residuals.

All calibration quantiles are computed strictly on the **validation set**
(never the test set) in `log1p` space to handle heavy-tailed creator views.
When mapped back with `expm1`, intervals naturally widen for larger creators
and remain strictly non-negative.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_split_conformal_quantiles(
    y_val_log: np.ndarray,
    y_pred_val_log: np.ndarray,
    nominal_coverage: float = 0.80,
) -> dict[str, float]:
    """Fit asymmetric split-conformal residual quantiles on validation data.

    Uses finite-sample conformal adjustment:
        alpha = 1 - nominal_coverage
        lower_q = quantile(residuals, alpha / 2)
        upper_q = quantile(residuals, 1 - alpha / 2)
    where residual = y_true_log - y_pred_log.
    """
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


def apply_conformal_interval(
    y_pred_log: np.ndarray,
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(point, low, high)` predictions in original non-negative scale."""
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    q_low = float(calibration["q_low_log"])
    q_high = float(calibration["q_high_log"])

    # Clip log values safely before expm1 to avoid overflow on extreme outliers.
    point_log = np.clip(y_pred_log, 0.0, 20.0)
    low_log = np.clip(np.minimum(y_pred_log + q_low, point_log), 0.0, 20.0)
    high_log = np.clip(np.maximum(y_pred_log + q_high, point_log), 0.0, 20.0)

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
