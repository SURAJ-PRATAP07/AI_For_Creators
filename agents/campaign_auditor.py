"""AGENT 3 — Campaign Auditor (`agents/campaign_auditor.py`).

Evaluates creator metric reliability, data sufficiency, and brand-content relevance.

Methods:
- `IsolationForest` multivariate anomaly detection on creator-level statistical features.
- Rule-based checks for unusual engagement spikes, extreme volatility, and low
  comment-to-like ratios.
- TF-IDF cosine similarity + category alignment bonus for brand-content relevance.

Ethics & Compliance:
Unusual engagement patterns are **risk signals**, NOT proof of fake followers or
fraud. All explanations use neutral, non-defamatory language.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class AuditReport:
    """Structured Campaign Auditor output for one creator."""

    creator_id: str
    content_category: str
    audit_risk_score: float          # 0–100 (higher = more risk signals)
    anomaly_score: float             # 0–100 derived from IsolationForest
    brand_relevance_score: float     # 0–100 text + category fit
    data_sufficiency: str            # "sufficient" | "limited" | "insufficient"
    post_count: int
    engagement_rate_median: float
    view_cv: float                   # std / mean volatility
    risk_flags: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CampaignAuditorAgent:
    """Assesses creator reliability signals and campaign brand-content fit."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def audit(
        self,
        unified_df: pd.DataFrame,
        brief_text: str,
        preferred_categories: list[str] | None = None,
        as_of_date: pd.Timestamp | None = None,
    ) -> dict[str, AuditReport]:
        """Audit every creator for anomalies, data sufficiency, and brand relevance."""
        df = unified_df.copy()
        df["post_date"] = pd.to_datetime(df["post_date"], utc=True)
        if as_of_date is not None:
            cutoff = pd.to_datetime(as_of_date, utc=True)
            df = df[df["post_date"] < cutoff].copy()

        if df.empty:
            raise ValueError("CampaignAuditorAgent received no posts to audit.")

        preferred_set = {c.strip().lower() for c in (preferred_categories or []) if c.strip()}
        creator_rows: list[dict[str, Any]] = []
        creator_texts: list[str] = []

        for cid, grp in df.groupby("creator_id", sort=True):
            views = grp["views"].astype(float)
            likes = grp["likes"].fillna(0).astype(float)
            comments = grp["comments"].fillna(0).astype(float)
            ers = grp["engagement_rate"].fillna(0).astype(float)

            post_count = int(len(grp))
            mean_views = float(views.mean())
            std_views = float(views.std()) if post_count > 1 else 0.0
            median_views = float(views.median())
            view_cv = float(std_views / max(mean_views, 1.0))
            spike_ratio = float(views.max() / max(median_views, 1.0))

            er_median = float(ers.median())
            er_std = float(ers.std()) if post_count > 1 else 0.0
            like_sum = float(likes.sum())
            comment_to_like = float(comments.sum() / max(like_sum, 1.0))
            zero_like_pct = float((likes == 0).mean())
            primary_cat = str(grp["content_category"].mode().iloc[0]).lower()

            # Combine category label + most RECENT 25 captions (not oldest!) for TF-IDF relevance.
            recent_captions = (
                grp.sort_values("post_date")["caption"].fillna("").astype(str).tail(25).tolist()
            )
            joined_captions = " ".join(recent_captions)
            creator_texts.append(f"{primary_cat.replace('_', ' ')} {joined_captions}")

            creator_rows.append(
                {
                    "creator_id": str(cid),
                    "content_category": primary_cat,
                    "post_count": post_count,
                    "er_median": er_median,
                    "er_std": er_std,
                    "view_cv": view_cv,
                    "spike_ratio": spike_ratio,
                    "comment_to_like": comment_to_like,
                    "zero_like_pct": zero_like_pct,
                }
            )

        metrics_df = pd.DataFrame(creator_rows)

        # Multivariate IsolationForest anomaly signal (scaled 0–100, higher = more unusual).
        iso_cols = ["er_median", "er_std", "view_cv", "spike_ratio", "comment_to_like"]
        X_iso = metrics_df[iso_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        if len(metrics_df) >= 8:
            iso = IsolationForest(
                n_estimators=200,
                contamination=0.12,
                random_state=self.random_state,
            )
            iso.fit(X_iso)
            raw_decision = -iso.decision_function(X_iso)  # Higher = more anomalous
            lo, hi = float(raw_decision.min()), float(raw_decision.max())
            if hi > lo:
                iso_scores = 10.0 + 85.0 * ((raw_decision - lo) / (hi - lo))
            else:
                iso_scores = np.full(len(metrics_df), 25.0)
        else:
            iso_scores = np.full(len(metrics_df), 25.0)

        # TF-IDF brand-content relevance similarity against the campaign brief.
        query_text = f"{brief_text} {' '.join(c.replace('_', ' ') for c in preferred_set)}".strip()
        if query_text and any(t.strip() for t in creator_texts):
            vec = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
            matrix = vec.fit_transform(creator_texts + [query_text])
            sims = cosine_similarity(matrix[:-1], matrix[-1:]).ravel()
            sim_max = float(sims.max()) if sims.max() > 0 else 1.0
            rel_base = (sims / sim_max) * 70.0
        else:
            rel_base = np.full(len(metrics_df), 35.0)

        # Compute peer thresholds for transparent statistical risk flags.
        er_p95 = float(metrics_df["er_median"].quantile(0.95)) if len(metrics_df) >= 5 else 0.25
        ctl_p10 = float(metrics_df["comment_to_like"].quantile(0.10)) if len(metrics_df) >= 5 else 0.001

        reports: dict[str, AuditReport] = {}
        for idx, row in metrics_df.iterrows():
            cid = str(row["creator_id"])
            cat = str(row["content_category"])
            anomaly_score = float(iso_scores[idx])
            flags: list[str] = []
            rule_penalty = 0.0

            # Data sufficiency rule.
            n_posts = int(row["post_count"])
            if n_posts >= 20:
                sufficiency = "sufficient"
            elif n_posts >= 10:
                sufficiency = "limited"
                flags.append(f"limited history ({n_posts} posts observed)")
                rule_penalty += 12.0
            else:
                sufficiency = "insufficient"
                flags.append(f"insufficient history ({n_posts} posts observed)")
                rule_penalty += 25.0

            # Statistical anomaly risk signals (strictly neutral phrasing).
            if float(row["spike_ratio"]) >= 12.0:
                flags.append(
                    f"high view spike ratio ({row['spike_ratio']:.1f}× median) — performance may depend on viral hits"
                )
                rule_penalty += 15.0
            if float(row["view_cv"]) >= 2.0:
                flags.append(
                    f"high view volatility (CV={row['view_cv']:.2f}) — wide post-to-post variance"
                )
                rule_penalty += 12.0
            if float(row["er_median"]) >= max(er_p95, 0.10):
                flags.append(
                    f"unusually elevated median engagement rate ({row['er_median']*100:.2f}%) vs peers — review audience quality before spend"
                )
                rule_penalty += 10.0
            if float(row["comment_to_like"]) <= ctl_p10 and float(row["er_median"]) >= 0.02:
                flags.append(
                    "low comment-to-like ratio relative to peers — signal worth verifying manually"
                )
                rule_penalty += 10.0
            if float(row["zero_like_pct"]) >= 0.30:
                flags.append(
                    f"likes unavailable or zero on {row['zero_like_pct']*100:.0f}% of sampled posts"
                )
                rule_penalty += 15.0

            # Composite audit risk (blend of IsolationForest score + documented rule signals).
            audit_risk = float(np.clip(0.55 * anomaly_score + 0.45 * min(rule_penalty * 1.4, 100.0), 0.0, 100.0))

            # Brand relevance combines TF-IDF text fit + explicit preferred-category match bonus.
            cat_bonus = 30.0 if (preferred_set and cat in preferred_set) else 0.0
            brand_rel = float(np.clip(rel_base[idx] + cat_bonus, 0.0, 100.0))

            if flags:
                flag_text = "; ".join(flags)
                explanation = (
                    f"Risk signals noted ({audit_risk:.1f}/100): {flag_text}. "
                    f"Note: signals indicate variance or anomalies to review, not proof of fraud. "
                    f"Brand relevance: {brand_rel:.1f}/100."
                )
            else:
                explanation = (
                    f"Consistent historical pattern (risk signal: {audit_risk:.1f}/100, "
                    f"data sufficiency: {sufficiency}). Brand relevance: {brand_rel:.1f}/100."
                )

            reports[cid] = AuditReport(
                creator_id=cid,
                content_category=cat,
                audit_risk_score=round(audit_risk, 1),
                anomaly_score=round(anomaly_score, 1),
                brand_relevance_score=round(brand_rel, 1),
                data_sufficiency=sufficiency,
                post_count=n_posts,
                engagement_rate_median=round(float(row["er_median"]), 5),
                view_cv=round(float(row["view_cv"]), 2),
                risk_flags=flags,
                explanation=explanation,
            )

        return reports
