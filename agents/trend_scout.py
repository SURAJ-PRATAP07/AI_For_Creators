"""AGENT 1 — Trend Scout (`agents/trend_scout.py`).

Predicts which content categories are likely to grow in the coming weeks using
historical post time-series analysis (Pandas, NumPy, and Statsmodels).

Responsibilities:
- Weekly time-series aggregation per category.
- Rolling moving averages & recent vs. prior period growth rate.
- Holt/exponential smoothing (`statsmodels`) forecast when enough history exists.
- Classify momentum: 'growing', 'stable', or 'declining'.
- Produce normalised `trend_score` (0–100), plain-English explanation,
  forecast confidence, and honest data limitations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrendReport:
    """Structured Trend Scout output for one content category."""

    content_category: str
    trend_score: float               # 0–100 normalised across categories
    momentum_label: str              # "growing" | "stable" | "declining"
    views_growth_pct: float          # Recent window vs prior window %
    engagement_growth_pct: float     # Recent window vs prior window %
    recent_avg_engagement_rate: float
    forecast_next_period_views: float | None
    forecast_method: str
    weeks_observed: int
    posts_recent_window: int
    confidence: str                  # "high" | "medium" | "low"
    explanation: str
    limitations: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_pct_change(recent: float, prior: float) -> float:
    """Bounded percentage change avoiding division-by-zero blowups."""
    if prior <= 0:
        return 0.0
    return float(np.clip((recent - prior) / prior * 100.0, -90.0, 250.0))


def _forecast_next_step(series: pd.Series) -> tuple[float | None, str]:
    """Use statsmodels ExponentialSmoothing when enough non-zero weeks exist."""
    clean = series.astype(float).dropna()
    if len(clean) >= 6:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing  # type: ignore

            # Dampened additive trend avoids unrealistic runaway forecasts.
            model = ExponentialSmoothing(
                clean.to_numpy(),
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True)
            pred = float(np.maximum(fit.forecast(1)[0], 0.0))
            return pred, "statsmodels_damped_holt"
        except Exception:
            pass

    if len(clean) >= 3:
        return float(clean.tail(3).mean()), "3_period_moving_average"
    if len(clean) >= 1:
        return float(clean.mean()), "simple_mean"
    return None, "insufficient_data"


class TrendScoutAgent:
    """Analyses category-level engagement and view trends across historical posts."""

    def __init__(self, recent_weeks: int = 4, prior_weeks: int = 4) -> None:
        self.recent_weeks = recent_weeks
        self.prior_weeks = prior_weeks

    def analyze(
        self,
        unified_df: pd.DataFrame,
        as_of_date: pd.Timestamp | None = None,
    ) -> dict[str, TrendReport]:
        """Compute `TrendReport` for every category present in `unified_df`.

        If `as_of_date` is provided (e.g. during historical backtesting), strictly
        uses posts published before `as_of_date`.
        """
        df = unified_df.copy()
        df["post_date"] = pd.to_datetime(df["post_date"], utc=True)
        if as_of_date is not None:
            cutoff = pd.to_datetime(as_of_date, utc=True)
            df = df[df["post_date"] < cutoff].copy()

        if df.empty:
            raise ValueError("TrendScoutAgent received no posts to analyse.")

        df["week"] = df["post_date"].dt.tz_convert(None).dt.to_period("W").dt.start_time
        df["engagement"] = (
            df["likes"].fillna(0) + df["comments"].fillna(0) + df["shares"].fillna(0)
        )

        # Collect raw momentum metrics per category before normalising 0–100.
        raw_stats: list[dict[str, Any]] = []
        # Exclude very recent immature uploads (< 3 days old) ONLY when the dataset ends near
        # collection time (i.e. contains un-aged uploads). Avoids double-filtering already-mature
        # datasets produced by `utils/privacy.py` (MIN_AGE_DAYS=30).
        end_date = df["post_date"].max()
        now_utc = pd.Timestamp.now(tz="UTC")
        has_recent_uploads = (now_utc - end_date).total_seconds() < 14 * 86400
        if has_recent_uploads:
            mature_df = df[(end_date - df["post_date"]).dt.total_seconds() >= 3 * 86400]
            analysis_df = mature_df if len(mature_df) >= 0.5 * len(df) else df
            maturity_label = "excluding <3d uploads"
        else:
            analysis_df = df
            maturity_label = "pre-filtered mature posts"
        analysis_end = analysis_df["post_date"].max()
        recent_start = analysis_end - pd.Timedelta(weeks=self.recent_weeks)
        prior_start = recent_start - pd.Timedelta(weeks=self.prior_weeks)

        for category, cat_df in analysis_df.groupby("content_category", sort=True):
            weekly = (
                cat_df.groupby("week")
                .agg(
                    median_views=("views", "median"),
                    median_eng=("engagement", "median"),
                    avg_er=("engagement_rate", "mean"),
                    post_count=("post_id", "count"),
                )
                .sort_index()
            )

            recent_df = cat_df[cat_df["post_date"] > recent_start]
            prior_df = cat_df[(cat_df["post_date"] > prior_start) & (cat_df["post_date"] <= recent_start)]

            # Prefer within-creator ("same-store") median growth so a prolific small channel
            # cannot skew the entire category downward via composition shift.
            same_store_n = 0
            if len(recent_df) >= 5 and len(prior_df) >= 5:
                r_v = recent_df.groupby("creator_id")["views"].median()
                p_v = prior_df.groupby("creator_id")["views"].median()
                r_e = recent_df.groupby("creator_id")["engagement"].median()
                p_e = prior_df.groupby("creator_id")["engagement"].median()
                paired_v = pd.concat([r_v.rename("r"), p_v.rename("p")], axis=1).dropna()
                paired_e = pd.concat([r_e.rename("r"), p_e.rename("p")], axis=1).dropna()
                if len(paired_v) >= 2 and len(paired_e) >= 2:
                    same_store_n = int(len(paired_v))
                    v_growth_series = [
                        _safe_pct_change(float(row["r"]), float(row["p"]))
                        for _, row in paired_v.iterrows()
                    ]
                    e_growth_series = [
                        _safe_pct_change(float(row["r"]), float(row["p"]))
                        for _, row in paired_e.iterrows()
                    ]
                    views_growth = float(np.median(v_growth_series))
                    eng_growth = float(np.median(e_growth_series))
                    rec_er = float(recent_df["engagement_rate"].mean())
                    window_note = (
                        f"within-creator median over last {self.recent_weeks}w vs prior "
                        f"{self.prior_weeks}w ({same_store_n} active creators, {maturity_label})"
                    )
                else:
                    views_growth = _safe_pct_change(
                        float(recent_df["views"].median()), float(prior_df["views"].median())
                    )
                    eng_growth = _safe_pct_change(
                        float(recent_df["engagement"].median()), float(prior_df["engagement"].median())
                    )
                    rec_er = float(recent_df["engagement_rate"].mean())
                    window_note = (
                        f"pooled last {self.recent_weeks}w vs prior {self.prior_weeks}w "
                        f"({maturity_label})"
                    )
            else:
                mid = max(len(weekly) // 2, 1)
                views_growth = _safe_pct_change(
                    float(weekly["median_views"].iloc[mid:].median()),
                    float(weekly["median_views"].iloc[:mid].median()),
                )
                eng_growth = _safe_pct_change(
                    float(weekly["median_eng"].iloc[mid:].median()),
                    float(weekly["median_eng"].iloc[:mid].median()),
                )
                rec_er = float(weekly["avg_er"].iloc[mid:].mean())
                window_note = "recent half vs earlier half of observed history (sparse recent weeks)"

            forecast_views, forecast_method = _forecast_next_step(weekly["median_views"])

            # Combined raw momentum signal: weighted view growth, engagement growth, and ER level.
            base_views = float(weekly["median_views"].tail(4).median())
            outlook = views_growth if forecast_views is None else float(np.clip(_safe_pct_change(forecast_views, base_views), -100, 100))
            raw_momentum = 0.45 * eng_growth + 0.35 * outlook + 0.20 * (rec_er * 1000.0)

            weeks_obs = int(len(weekly))
            posts_recent = int(len(recent_df))
            if weeks_obs >= 10 and posts_recent >= 15:
                confidence = "high"
            elif weeks_obs >= 5 and posts_recent >= 5:
                confidence = "medium"
            else:
                confidence = "low"

            if eng_growth >= 10.0 or views_growth >= 15.0:
                momentum = "growing"
            elif eng_growth <= -10.0 and views_growth <= -10.0:
                momentum = "declining"
            else:
                momentum = "stable"

            limitations = []
            if weeks_obs < 8:
                limitations.append(f"short time series ({weeks_obs} weeks observed)")
            if posts_recent < 10:
                limitations.append(f"sparse recent volume ({posts_recent} posts in window)")
            limitations.append("category trend reflects sampled creators, not platform-wide volume")

            explanation = (
                f"'{category}' is {momentum} ({window_note}): median views {views_growth:+.1f}%, "
                f"median engagement {eng_growth:+.1f}%, avg ER {rec_er * 100:.2f}% "
                f"(forecast method: {forecast_method})."
            )

            raw_stats.append(
                {
                    "content_category": str(category),
                    "raw_momentum": raw_momentum,
                    "momentum_label": momentum,
                    "views_growth_pct": round(views_growth, 2),
                    "engagement_growth_pct": round(eng_growth, 2),
                    "recent_avg_engagement_rate": round(rec_er, 5),
                    "forecast_next_period_views": round(forecast_views, 1)
                    if forecast_views is not None
                    else None,
                    "forecast_method": forecast_method,
                    "weeks_observed": weeks_obs,
                    "posts_recent_window": posts_recent,
                    "confidence": confidence,
                    "explanation": explanation,
                    "limitations": "; ".join(limitations),
                }
            )

        # Min-max normalise raw momentum to a readable 20–95 trend score (avoids artificial 0/100 extremes).
        vals = np.array([s["raw_momentum"] for s in raw_stats], dtype=float)
        vmin, vmax = float(vals.min()), float(vals.max())
        reports: dict[str, TrendReport] = {}
        for item in raw_stats:
            if vmax > vmin:
                norm = 20.0 + 75.0 * ((item["raw_momentum"] - vmin) / (vmax - vmin))
            else:
                norm = 55.0
            reports[item["content_category"]] = TrendReport(
                content_category=item["content_category"],
                trend_score=round(float(norm), 1),
                momentum_label=item["momentum_label"],
                views_growth_pct=item["views_growth_pct"],
                engagement_growth_pct=item["engagement_growth_pct"],
                recent_avg_engagement_rate=item["recent_avg_engagement_rate"],
                forecast_next_period_views=item["forecast_next_period_views"],
                forecast_method=item["forecast_method"],
                weeks_observed=item["weeks_observed"],
                posts_recent_window=item["posts_recent_window"],
                confidence=item["confidence"],
                explanation=item["explanation"],
                limitations=item["limitations"],
            )

        return reports
