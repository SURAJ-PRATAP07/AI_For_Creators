"""Runtime inference loader for the trained Influencer Intel ML model.

Always loads persisted model artifacts from `models/`. Never retrains on user
requests and never falls back to hardcoded predictions.
Supports both global and Mondrian volatility-bucketed split-conformal intervals,
plus lightweight training-range shift flags (`feature_ranges` P01–P99).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.calibration import apply_conformal_interval
from utils.config import MODELS_DIR


class InfluencerIntelPredictor:
    """Loaded trained ML predictor for post views and engagement with 80% (P10–P90) intervals."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        meta_path = models_dir / "model_metadata.json"
        views_path = models_dir / "views_model.joblib"
        eng_path = models_dir / "engagement_model.joblib"

        if not meta_path.exists() or not views_path.exists() or not eng_path.exists():
            raise FileNotFoundError(
                f"Trained Influencer Intel artifacts not found in {models_dir}. "
                "Run `python scripts/phase2_train_evaluate.py` first."
            )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_columns: list[str] = list(self.metadata["feature_columns"])
        self.views_model = joblib.load(views_path)
        self.engagement_model = joblib.load(eng_path)
        self.views_calibration: dict[str, Any] = self.metadata["calibration"]["views"]
        self.eng_calibration: dict[str, Any] = self.metadata["calibration"]["engagement"]
        self.feature_ranges: dict[str, dict[str, float]] = self.metadata.get("feature_ranges", {})

    def _compute_shift_flags(self, features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Flag rows where key features fall outside training P01–P99 bounds."""
        n = len(features_df)
        shift_counts = np.zeros(n, dtype=int)
        for col, bounds in self.feature_ranges.items():
            if col not in features_df.columns:
                continue
            vals = features_df[col].to_numpy(dtype=float)
            outside = np.isfinite(vals) & ((vals < float(bounds["p01"])) | (vals > float(bounds["p99"])))
            shift_counts += outside.astype(int)
        # Flag only when >= 2 key features fall outside P01–P99 simultaneously.
        shift_flags = shift_counts >= 2
        return shift_flags, shift_counts

    def predict_dataframe(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict views, engagement, calibrated P10–P90 intervals, and shift flags."""
        missing = [c for c in self.feature_columns if c not in features_df.columns]
        if missing:
            raise ValueError(f"Inference DataFrame missing required feature columns: {missing}")

        X = features_df[self.feature_columns].copy()
        vol = (
            features_df["recent_cv_views"].fillna(0.0).to_numpy(dtype=float)
            if "recent_cv_views" in features_df.columns
            else None
        )

        pred_views_log = self.views_model.predict(X)
        pred_eng_log = self.engagement_model.predict(X)

        v_pt, v_lo, v_hi = apply_conformal_interval(pred_views_log, self.views_calibration, volatility=vol)
        e_pt, e_lo, e_hi = apply_conformal_interval(pred_eng_log, self.eng_calibration, volatility=vol)
        shift_flags, shift_counts = self._compute_shift_flags(features_df)

        out = pd.DataFrame(
            {
                "creator_id": features_df["creator_id"].values,
                "predicted_views": np.round(v_pt, 1),
                "views_low_80": np.round(v_lo, 1),
                "views_high_80": np.round(v_hi, 1),
                "predicted_engagement": np.round(e_pt, 1),
                "eng_low_80": np.round(e_lo, 1),
                "eng_high_80": np.round(e_hi, 1),
                "shift_flag": shift_flags,
                "shift_feature_count": shift_counts,
                "model_version": self.metadata["model_version"],
            }
        )
        return out