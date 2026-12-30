"""Fair multi-window rolling backtest ("Time Machine"): past-only training, equal k picks.

At each chronological cutoff (60%, 70%, 80%, 90% of history):
- Trains ONLY on posts published strictly before `cutoff`.
- Prices creators strictly from pre-cutoff history (`SIMULATED` fees).
- Picks exactly `k` creators fitting `budget` for every strategy:
  1. `model_rf`       — production-aligned Random Forest pipeline (`log1p` target)
  2. `model_hgb`      — lightweight HistGradientBoosting residual median model
  3. `recent_average` — Baseline A (rolling 5-post engagement / fee)
  4. `most_followed`  — Naive Baseline (highest subscriber count snapshot)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.feature_engineering import CATEGORICAL_FEATURE_COLUMNS, FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
from ml.preprocessing import generate_simulated_creator_prices

RESIDUAL_FEATURES = [
    "prior_post_count",
    "lag_1_views",
    "lag_1_likes",
    "lag_1_engagement",
    "lag_1_engagement_rate",
    "rolling_5_mean_engagement",
    "rolling_10_median_engagement",
    "rolling_5_median_views",
    "rolling_10_median_views",
    "recent_cv_views",
]
CUTOFFS = (0.50, 0.58, 0.66, 0.74, 0.82, 0.90)


def _pick(table: pd.DataFrame, score_col: str, k: int, budget: float) -> tuple[list[str], int]:
    """Select best-ranked `k` creators fitting `budget` while reserving room for remaining picks."""
    chosen: list[str] = []
    spent = 0.0
    cheap = table["price"].sort_values()
    for cid, row in table.sort_values(score_col, ascending=False).iterrows():
        left = k - len(chosen) - 1
        reserve = float(cheap.drop(labels=[*chosen, cid], errors="ignore").head(max(left, 0)).sum())
        if spent + float(row.price) + reserve <= budget:
            chosen.append(str(cid))
            spent += float(row.price)
        if len(chosen) == k:
            break
    return chosen, int(round(spent))


def _fit_rf_pipeline(past_df: pd.DataFrame) -> Pipeline:
    """Fit production-aligned Random Forest pipeline strictly on `past_df`."""
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURE_COLUMNS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURE_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    pipe = Pipeline(
        [
            ("preprocessor", pre),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(past_df[FEATURE_COLUMNS], np.log1p(np.maximum(past_df["target_engagement"].to_numpy(), 0.0)))
    return pipe


def run_time_machine(
    features: pd.DataFrame,
    unified: pd.DataFrame,
    q: float,
    budget: float = 1_000_000,
    k: int = 5,
) -> dict[str, Any]:
    """Run one strictly past-only chronological backtest window."""
    f = features.assign(post_date=pd.to_datetime(features["post_date"], utc=True))
    f = f[f["prior_post_count"] >= 5].sort_values("post_date")
    start = f["post_date"].quantile(q)
    end = f["post_date"].quantile(min(q + 0.08, 1.0))

    past = f[f["post_date"] < start].copy()
    window = f[(f["post_date"] >= start) & (f["post_date"] <= end)].copy()

    # Strategy 1: Production-aligned Random Forest
    rf_pipe = _fit_rf_pipeline(past)

    # Strategy 2: Lightweight HistGradientBoosting quantile-0.5 residual model
    base_fn = lambda d: np.log1p(np.maximum(d["rolling_10_median_engagement"].fillna(0.0), 0.0))  # noqa: E731
    hgb = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.5,
        max_iter=150,
        learning_rate=0.03,
        max_leaf_nodes=15,
        random_state=42,
    )
    hgb.fit(
        past[RESIDUAL_FEATURES],
        np.log1p(np.maximum(past["target_engagement"].to_numpy(), 0.0)) - base_fn(past),
    )

    # First post in window per creator holds ONLY pre-cutoff lagged features.
    t = window.groupby("creator_id", as_index=True).first()
    prices = generate_simulated_creator_prices(unified, cutoff_date=start).set_index("creator_id")
    t = t.join(prices[["estimated_price_inr", "follower_count_snapshot"]], how="inner")
    t["price"] = t["estimated_price_inr"].astype(float)

    t["model_rf"] = np.expm1(np.clip(rf_pipe.predict(t[FEATURE_COLUMNS]), 0.0, 20.0)) / t["price"]
    t["model_hgb"] = np.expm1(np.clip(base_fn(t) + hgb.predict(t[RESIDUAL_FEATURES]), 0.0, 20.0)) / t["price"]
    t["recent_average"] = t["rolling_5_mean_engagement"].fillna(0.0) / t["price"]
    t["most_followed"] = t["follower_count_snapshot"].fillna(0.0)

    realised = window.groupby("creator_id")["target_engagement"].mean()
    strategies: dict[str, dict[str, Any]] = {}
    for name in ("model_rf", "model_hgb", "recent_average", "most_followed"):
        ids, spent = _pick(t, name, k, budget)
        total = float(realised.reindex(ids).sum())
        strategies[name] = {
            "picks": ids,
            "spend_inr": spent,
            "engagement": round(total),
            "per_lakh": round(total / max(spent, 1) * 1e5),
        }

    return {
        "cutoff": str(start.date()),
        "window_end": str(end.date()),
        "budget_inr": int(budget),
        "k_picks": int(k),
        "strategies": strategies,
    }


def summarise_folds(folds: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate win counts and average efficiency lifts across rolling folds."""
    n = len(folds)
    if n == 0:
        return {}

    def _agg(primary: str, baseline: str) -> tuple[int, float]:
        wins = 0
        lifts = []
        for f in folds:
            p = f["strategies"][primary]["per_lakh"]
            b = f["strategies"][baseline]["per_lakh"]
            if p > b:
                wins += 1
            if b > 0:
                lifts.append((p - b) / b * 100.0)
        return wins, round(float(np.mean(lifts)), 2) if lifts else 0.0

    rf_wins_mf, rf_lift_mf = _agg("model_rf", "most_followed")
    rf_wins_ra, rf_lift_ra = _agg("model_rf", "recent_average")
    hgb_wins_mf, hgb_lift_mf = _agg("model_hgb", "most_followed")
    hgb_wins_ra, hgb_lift_ra = _agg("model_hgb", "recent_average")

    return {
        "windows_total": n,
        "rf_wins_vs_most_followed": rf_wins_mf,
        "rf_avg_lift_vs_most_followed_pct": rf_lift_mf,
        "rf_wins_vs_recent_avg": rf_wins_ra,
        "rf_avg_lift_vs_recent_avg_pct": rf_lift_ra,
        "hgb_wins_vs_most_followed": hgb_wins_mf,
        "hgb_avg_lift_vs_most_followed_pct": hgb_lift_mf,
        "hgb_wins_vs_recent_avg": hgb_wins_ra,
        "hgb_avg_lift_vs_recent_avg_pct": hgb_lift_ra,
    }
