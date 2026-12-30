"""Automated Phase 2 tests: calibration, baseline honesty, training persistence, and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.calibration import (
    apply_conformal_interval,
    evaluate_interval_coverage,
    fit_mondrian_conformal_quantiles,
    fit_split_conformal_quantiles,
)
from ml.feature_engineering import build_features
from ml.predict import InfluencerIntelPredictor
from ml.train_model import train_influencer_intel


def _make_feature_fixture() -> pd.DataFrame:
    """Create minimal synthetic fixture purely for unit-testing ML pipeline code."""
    rng = np.random.default_rng(7)
    rows = []
    base = pd.Timestamp("2025-01-01T09:00:00Z")
    for c_idx in range(1, 7):
        base_views = 8_000 * c_idx
        for p_idx in range(20):
            ts = base + pd.Timedelta(days=p_idx * 3 + c_idx)
            views = max(500.0, base_views * (1.0 + 0.02 * p_idx) + rng.normal(0, 800))
            likes = max(10.0, views * 0.045)
            comments = max(1.0, views * 0.004)
            rows.append(
                {
                    "creator_id": f"CR_{c_idx:03d}",
                    "platform": "youtube",
                    "post_id": f"p_{c_idx}_{p_idx}",
                    "post_date": ts,
                    "follower_count": float(20_000 * c_idx),
                    "content_category": "skincare" if c_idx <= 3 else "fitness",
                    "content_format": "short" if p_idx % 2 == 0 else "video",
                    "caption": "Morning routine #skincare #college",
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "shares": np.nan,
                    "engagement_rate": (likes + comments) / views,
                }
            )
    return build_features(pd.DataFrame(rows))


def test_split_conformal_calibration_coverage() -> None:
    rng = np.random.default_rng(42)
    y_val_log = 9.0 + rng.normal(0, 0.5, size=200)
    y_pred_val_log = np.full(200, 9.0)
    cal = fit_split_conformal_quantiles(y_val_log, y_pred_val_log, nominal_coverage=0.80)

    y_test_log = 9.0 + rng.normal(0, 0.5, size=500)
    y_pred_test_log = np.full(500, 9.0)
    pt, lo, hi = apply_conformal_interval(y_pred_test_log, cal)

    assert np.all(lo <= pt) and np.all(pt <= hi)
    cov = evaluate_interval_coverage(np.expm1(y_test_log), lo, hi, nominal_coverage=0.80)
    assert 0.72 <= cov["empirical_coverage"] <= 0.88


def test_train_save_load_predict_roundtrip(tmp_path) -> None:
    features_df = _make_feature_fixture()
    report = train_influencer_intel(features_df, models_dir=tmp_path, run_llm_baseline=False)

    assert (tmp_path / "views_model.joblib").exists()
    assert (tmp_path / "engagement_model.joblib").exists()
    assert (tmp_path / "model_metadata.json").exists()
    assert (tmp_path / "evaluation_report.json").exists()
    assert report["views"]["baseline_llm"]["status"] == "skipped"

    predictor = InfluencerIntelPredictor(models_dir=tmp_path)
    preds = predictor.predict_dataframe(features_df.tail(10))

    assert len(preds) == 10
    assert (preds["predicted_views"] >= 0).all()
    assert (preds["views_low_80"] <= preds["predicted_views"]).all()
    assert (preds["predicted_views"] <= preds["views_high_80"]).all()
    assert (preds["eng_low_80"] <= preds["predicted_engagement"]).all()
    assert (preds["predicted_engagement"] <= preds["eng_high_80"]).all()
    assert "shift_flag" in preds.columns


def test_mondrian_conformal_differentiates_volatility_buckets() -> None:
    rng = np.random.default_rng(123)
    n = 200
    vol = np.concatenate([np.full(n // 2, 0.2), np.full(n // 2, 1.8)])
    noise = np.concatenate([rng.normal(0, 0.25, n // 2), rng.normal(0, 0.90, n // 2)])
    y_val_log = 9.0 + noise
    y_pred_log = np.full(n, 9.0)

    cal = fit_mondrian_conformal_quantiles(y_val_log, y_pred_log, vol, nominal_coverage=0.80)
    assert cal["method"] == "mondrian_volatility_split_conformal_log1p"

    _, lo, hi = apply_conformal_interval(np.full(n, 9.0), cal, volatility=vol)
    low_vol_width = np.median((hi - lo)[: n // 2])
    high_vol_width = np.median((hi - lo)[n // 2 :])
    assert high_vol_width > low_vol_width
