"""AGENT 2 — Influencer Intel (`agents/influencer_intel.py`).

Wraps our **team-trained** ML model (`ml/predict.py`) to predict each creator's
likely next-post performance (views, engagement, and calibrated 80% prediction
intervals), compare against their own recent historical average, and quantify
prediction confidence.

Never uses an LLM prompt as a substitute for the trained model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.predict import InfluencerIntelPredictor
from utils.config import MODELS_DIR


@dataclass
class CreatorPrediction:
    """Structured Influencer Intel prediction for one creator's upcoming post."""

    creator_id: str
    content_category: str
    dominant_format: str
    follower_count_snapshot: float
    predicted_views: float
    views_low_80: float
    views_high_80: float
    predicted_engagement: float
    eng_low_80: float
    eng_high_80: float
    recent_avg_views: float
    recent_avg_engagement: float
    delta_views_vs_avg_pct: float
    delta_eng_vs_avg_pct: float
    relative_uncertainty: float      # (high - low) / max(predicted, 1)
    prior_post_count: int
    confidence: str                  # "high" | "medium" | "low"
    model_version: str
    selected_model_type: str
    explanation: str
    reliability_label: str = "MODERATE"   # "HIGH" | "MODERATE" | "LOW" | "INSUFFICIENT_DATA"
    shift_flag: bool = False
    shift_feature_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_delta_pct(pred: float, baseline: float) -> float:
    if baseline <= 0:
        return 0.0
    return float(np.clip((pred - baseline) / baseline * 100.0, -90.0, 300.0))


class InfluencerIntelAgent:
    """Generates dynamic ML predictions per creator using saved trained artifacts."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.predictor = InfluencerIntelPredictor(models_dir=models_dir)
        self.model_version = str(self.predictor.metadata["model_version"])
        self.selected_model_type = str(
            self.predictor.metadata.get("selected_models", {}).get("views", "trained_ml")
        )

    def predict_creators(
        self,
        features_df: pd.DataFrame,
        as_of_date: pd.Timestamp | None = None,
    ) -> dict[str, CreatorPrediction]:
        """Predict next-post views & engagement for every creator from latest pre-cutoff row.

        When `as_of_date` is specified (e.g., for historical backtesting), uses only
        rows strictly prior to `as_of_date` so zero future leakage occurs.
        """
        df = features_df.copy()
        df["post_date"] = pd.to_datetime(df["post_date"], utc=True)
        if as_of_date is not None:
            cutoff = pd.to_datetime(as_of_date, utc=True)
            df = df[df["post_date"] < cutoff].copy()

        if df.empty:
            raise ValueError("InfluencerIntelAgent received no historical feature rows.")

        # Latest pre-publication feature row per creator represents their next upcoming post context.
        latest_rows = (
            df.sort_values(["creator_id", "post_date", "post_id"])
            .groupby("creator_id", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )

        # Compute recent 5-post averages per creator directly from `df` for delta comparison.
        recent_avgs: dict[str, tuple[float, float, int]] = {}
        for cid, grp in df.groupby("creator_id", sort=True):
            tail5 = grp.sort_values("post_date").tail(5)
            recent_avgs[str(cid)] = (
                float(tail5["views"].mean()),
                float(tail5["target_engagement"].mean())
                if "target_engagement" in tail5.columns
                else float((tail5["likes"].fillna(0) + tail5["comments"].fillna(0)).mean()),
                int(len(grp)),
            )

        preds_df = self.predictor.predict_dataframe(latest_rows)
        merged = latest_rows[
            ["creator_id", "content_category", "content_format", "follower_count"]
        ].merge(preds_df, on="creator_id", how="inner")

        results: dict[str, CreatorPrediction] = {}
        for _, row in merged.iterrows():
            cid = str(row["creator_id"])
            rec_views, rec_eng, n_posts = recent_avgs.get(cid, (0.0, 0.0, 0))
            pred_views = float(row["predicted_views"])
            pred_eng = float(row["predicted_engagement"])
            v_lo, v_hi = float(row["views_low_80"]), float(row["views_high_80"])
            e_lo, e_hi = float(row["eng_low_80"]), float(row["eng_high_80"])

            d_views = _safe_delta_pct(pred_views, rec_views)
            d_eng = _safe_delta_pct(pred_eng, rec_eng)
            rel_unc = float((v_hi - v_lo) / max(pred_views, 1.0))
            shift_flag = bool(row.get("shift_flag", False))
            shift_count = int(row.get("shift_feature_count", 0))

            if n_posts >= 25 and rel_unc <= 3.0 and not shift_flag:
                confidence = "high"
            elif n_posts >= 12:
                confidence = "medium"
            else:
                confidence = "low"

            # Explicit empirical reliability label (never framed as a probability).
            if n_posts < 10:
                reliability_label = "INSUFFICIENT_DATA"
            elif shift_flag or rel_unc > 5.0 or n_posts < 15:
                reliability_label = "LOW"
            elif n_posts >= 25 and rel_unc <= 3.0:
                reliability_label = "HIGH"
            else:
                reliability_label = "MODERATE"

            shift_note = f" Training-range shift detected ({shift_count} features)." if shift_flag else ""
            explanation = (
                f"Trained {self.selected_model_type} ({self.model_version}) predicts typical post (P50): "
                f"{pred_views:,.0f} views [P10–P90: {v_lo:,.0f}–{v_hi:,.0f}] ({d_views:+.1f}% vs recent avg) "
                f"and {pred_eng:,.0f} engagements [P10–P90: {e_lo:,.0f}–{e_hi:,.0f}] "
                f"({d_eng:+.1f}% vs recent avg) from {n_posts} historical posts. "
                f"Reliability: {reliability_label}.{shift_note}"
            )

            results[cid] = CreatorPrediction(
                creator_id=cid,
                content_category=str(row["content_category"]),
                dominant_format=str(row["content_format"]),
                follower_count_snapshot=float(row["follower_count"]),
                predicted_views=round(pred_views, 1),
                views_low_80=round(v_lo, 1),
                views_high_80=round(v_hi, 1),
                predicted_engagement=round(pred_eng, 1),
                eng_low_80=round(e_lo, 1),
                eng_high_80=round(e_hi, 1),
                recent_avg_views=round(rec_views, 1),
                recent_avg_engagement=round(rec_eng, 1),
                delta_views_vs_avg_pct=round(d_views, 2),
                delta_eng_vs_avg_pct=round(d_eng, 2),
                relative_uncertainty=round(rel_unc, 2),
                prior_post_count=n_posts,
                confidence=confidence,
                model_version=self.model_version,
                selected_model_type=self.selected_model_type,
                explanation=explanation,
                reliability_label=reliability_label,
                shift_flag=shift_flag,
                shift_feature_count=shift_count,
            )

        return results
