"""Evaluation metrics and baseline comparisons for Phase 2 (Tests 1, 2, and 3).

Supports:
- Regression metrics on original scale (`MAE`, `RMSE`, `MedAE`, `R2`) + `MAE_log1p`.
- Baseline A: Creator's recent historical average (`rolling_5_mean_*`, with training
  global median fallback when a creator has no prior observation).
- Baseline B: LLM prompt-based prediction baseline (runs only if a real LLM API key
  is configured; otherwise reports an honest skipped status — never fabricates results).
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

from ml.feature_engineering import FEATURE_COLUMNS
from utils.config import get_gemini_model, get_llm_provider, get_secret


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute honest regression metrics in both original and log1p scales."""
    yt = np.maximum(np.asarray(y_true, dtype=float), 0.0)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    med_ae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 0 else float("nan")

    yt_log = np.log1p(yt)
    yp_log = np.log1p(yp)
    mae_log = float(mean_absolute_error(yt_log, yp_log))
    rmse_log = float(np.sqrt(mean_squared_error(yt_log, yp_log)))

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "median_ae": round(med_ae, 2),
        "r2": round(r2, 4) if np.isfinite(r2) else None,
        "mae_log1p": round(mae_log, 4),
        "rmse_log1p": round(rmse_log, 4),
        "n_samples": int(len(yt)),
    }


def predict_recent_average_baseline(
    df: pd.DataFrame,
    target_kind: str,
    train_fallback: float,
) -> np.ndarray:
    """Baseline A: predict creator's rolling 5-post historical average (pre-publication)."""
    col = "rolling_5_mean_views" if target_kind == "views" else "rolling_5_mean_engagement"
    preds = df[col].fillna(train_fallback).to_numpy(dtype=float)
    return np.maximum(preds, 0.0)


def _extract_first_number(text: str) -> float | None:
    """Parse a JSON integer/float or fallback number from an LLM prediction reply."""
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "predicted_views" in data:
            val = float(data["predicted_views"])
            return val if val >= 0 else None
    except Exception:
        pass
    match = re.search(r"(\d+(?:\.\d+)?)", text.replace(",", ""))
    if match:
        val = float(match.group(1))
        return val if val >= 0 else None
    return None


def evaluate_llm_baseline(
    test_df: pd.DataFrame,
    y_test_views: np.ndarray,
    max_samples: int = 50,
) -> dict[str, Any]:
    """Baseline B: prompt a real LLM using only pre-publication info for a subset of test posts.

    Uses structured JSON mode on Gemini to eliminate formatting parse failures and
    returns per-row predictions alongside summary metrics. Never fakes LLM numbers.
    """
    provider = get_llm_provider()
    api_key = get_secret("GEMINI_API_KEY") if provider == "gemini" else get_secret("OPENAI_API_KEY")
    if not api_key or api_key.lower().startswith("your_"):
        return {
            "status": "skipped",
            "provider": provider,
            "reason": (
                f"No {provider.upper()} API key configured in `.env`. "
                "Add a real key and re-run `scripts/phase2_train_evaluate.py` to execute Baseline B."
            ),
            "n_samples": 0,
        }

    sample = test_df.sample(min(max_samples, len(test_df)), random_state=42)
    sample_positions = test_df.index.get_indexer(sample.index)
    yt_sample = np.asarray(y_test_views)[sample_positions]
    preds: list[float] = []
    errors = 0
    model_name = get_gemini_model() if provider == "gemini" else "gpt-4o-mini"

    def _compact_val(v: Any) -> Any:
        if isinstance(v, (float, np.floating)):
            return None if not np.isfinite(v) else round(float(v), 4)
        return v

    for _, row in sample.iterrows():
        feat_payload = {c: _compact_val(row[c]) for c in FEATURE_COLUMNS}
        prompt = (
            "Predict the YouTube post views (single non-negative integer) using ONLY "
            "this pre-publication feature JSON. Return strictly JSON: {\"predicted_views\": <integer>}.\n"
            f"{json.dumps(feat_payload)}"
        )
        raw_text = ""
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                if provider == "gemini":
                    from google import genai  # type: ignore
                    from google.genai import types  # type: ignore

                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(timeout=20000),
                    )
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                        ),
                    )
                    raw_text = resp.text or ""
                else:
                    from openai import OpenAI  # type: ignore

                    client = OpenAI(api_key=api_key)
                    resp = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                        response_format={"type": "json_object"},
                    )
                    raw_text = resp.choices[0].message.content or ""
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            errors += 1
            preds.append(float("nan"))
            if errors >= 5 and all(np.isnan(preds)):
                return {
                    "status": "failed",
                    "provider": provider,
                    "model": model_name,
                    "reason": f"LLM baseline calls failed repeatedly: {last_exc}",
                    "n_samples": 0,
                }
            continue

        num = _extract_first_number(raw_text)
        if num is None:
            errors += 1
            preds.append(float("nan"))
        else:
            preds.append(num)

    preds_arr = np.asarray(preds, dtype=float)
    valid_mask = np.isfinite(preds_arr)
    if valid_mask.sum() < 5:
        return {
            "status": "failed",
            "provider": provider,
            "model": model_name,
            "reason": f"Too few valid numeric LLM predictions parsed ({int(valid_mask.sum())}).",
            "n_samples": int(valid_mask.sum()),
        }

    metrics = compute_regression_metrics(yt_sample[valid_mask], preds_arr[valid_mask])
    return {
        "status": "executed",
        "provider": provider,
        "model": model_name,
        "parse_failures": errors,
        "requested_samples": int(len(sample)),
        "valid_positions": [int(sample_positions[i]) for i in np.where(valid_mask)[0]],
        "valid_preds": [round(float(preds_arr[i]), 1) for i in np.where(valid_mask)[0]],
        "metrics_on_subset": metrics,
        "subset_note": (
            f"Evaluated on {int(valid_mask.sum())}/{len(sample)} random chronological test posts "
            f"(seed=42) using {model_name} JSON mode with identical pre-publication features."
        ),
    }
