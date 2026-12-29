"""Runtime inference loader for the trained Influencer Intel ML model.

Always loads persisted model artifacts from `models/`. Never retrains on user
requests and never falls back to hardcoded predictions.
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
    """Loaded trained ML predictor for post views and engagement with 80% intervals."""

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

    def predict_dataframe(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict views, engagement, and calibrated 80% intervals for rows in `features_df`."""
        missing = [c for c in self.feature_columns if c not in features_df.columns]
        if missing:
            raise ValueError(f"Inference DataFrame missing required feature columns: {missing}")

        X = features_df[self.feature_columns].copy()
        pred_views_log = self.views_model.predict(X)
        pred_eng_log = self.engagement_model.predict(X)

        v_pt, v_lo, v_hi = apply_conformal_interval(pred_views_log, self.views_calibration)
        e_pt, e_lo, e_hi = apply_conformal_interval(pred_eng_log, self.eng_calibration)

        # Engagement cannot logically exceed views in normal predictions; clip gently for display?
        # Keep raw model prediction unmanipulated for audit honesty, only ensure >= 0.
        out = pd.DataFrame(
            {
                "creator_id": features_df["creator_id"].values,
                "predicted_views": np.round(v_pt, 1),
                "views_low_80": np.round(v_lo, 1),
                "views_high_80": np.round(v_hi, 1),
                "predicted_engagement": np.round(e_pt, 1),
                "eng_low_80": np.round(e_lo, 1),
                "eng_high_80": np.round(e_hi, 1),
                "model_version": self.metadata["model_version"],
            }
        )
        return out
