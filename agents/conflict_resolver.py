"""Central Multi-Agent Conflict Resolution & Creator Scoring Engine.

Reconciles outputs from all three specialist agents:
- Agent 1: Trend Scout (`TrendReport`)
- Agent 2: Influencer Intel (`CreatorPrediction`)
- Agent 3: Campaign Auditor (`AuditReport`)

Key properties:
- Configurable scoring weights (from `utils/config.py`, overridable per run).
- Evaluates predicted performance **per INR** so emerging creators compete fairly.
- Explicitly detects and reports **agent disagreements** and lowers recommendation confidence.
- Excludes creators only via documented eligibility rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from agents.campaign_auditor import AuditReport
from agents.influencer_intel import CreatorPrediction
from agents.trend_scout import TrendReport
from utils.config import (
    DEFAULT_ELIGIBILITY_RULES,
    DEFAULT_SCORING_WEIGHTS,
    PRICE_LABEL_SIMULATED,
)


@dataclass
class ScoredCreator:
    """Unified multi-agent evaluation record consumed by Budget Optimiser & UI."""

    creator_id: str
    content_category: str
    dominant_format: str
    follower_count_snapshot: float
    estimated_price_inr: int
    price_source: str

    # Agent 1 (Trend Scout)
    trend_score: float
    momentum_label: str
    trend_confidence: str

    # Agent 2 (Influencer Intel)
    predicted_views: float
    views_low_80: float
    views_high_80: float
    predicted_engagement: float
    eng_low_80: float
    eng_high_80: float
    delta_views_vs_avg_pct: float
    delta_eng_vs_avg_pct: float
    intel_confidence: str
    relative_uncertainty: float
    value_per_lakh_inr: float

    # Agent 3 (Campaign Auditor)
    audit_risk_score: float
    brand_relevance_score: float
    data_sufficiency: str
    risk_flags: list[str]

    # Unified Conflict Resolution Output
    composite_score: float
    recommendation_confidence: str   # "high" | "medium" | "low"
    agent_conflict: bool
    conflict_reason: str
    eligible: bool
    ineligibility_reason: str
    rationale: str

    # Deterministic Campaign Verdict & Decision Metrics (appended with defaults for compatibility)
    verdict: str = "CONSIDER"          # "RECOMMENDED" | "CONSIDER" | "NOT RECOMMENDED"
    verdict_reasons: list[str] | None = None
    cost_per_1k_expected_views: float = 0.0
    conservative_views_p10: float = 0.0
    conservative_engagement_p10: float = 0.0
    engagement_quality_pct: float = 0.0
    reliability_label: str = "MODERATE"
    shift_flag: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalise_0_100(values: np.ndarray) -> np.ndarray:
    """Scale heavy-tailed positive values to 0–100 using log1p ratio-to-max.

    Unlike min-max scaling, ratio-to-max does NOT artificially exaggerate tiny
    gaps when candidate pools are small (e.g., 3,600 vs 4,400 -> ~98 vs 100).
    """
    clean = np.log1p(np.maximum(values, 0.0))
    hi = float(clean.max())
    if hi <= 0.0:
        return np.full(len(clean), 50.0)
    return 100.0 * (clean / hi)


class ConflictResolverEngine:
    """Combines all three agents into a single auditable creator decision score."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        eligibility_rules: dict[str, Any] | None = None,
    ) -> None:
        self.weights = {**DEFAULT_SCORING_WEIGHTS, **(weights or {})}
        self.eligibility_rules = {**DEFAULT_ELIGIBILITY_RULES, **(eligibility_rules or {})}

    def resolve(
        self,
        trend_reports: dict[str, TrendReport],
        intel_predictions: dict[str, CreatorPrediction],
        audit_reports: dict[str, AuditReport],
        prices_df: pd.DataFrame,
        objective: str = "engagement",
        risk_tolerance: str = "medium",
        excluded_creators: list[str] | None = None,
        category_focus_boost: dict[str, float] | None = None,
    ) -> list[ScoredCreator]:
        """Produce ranked `ScoredCreator` list with conflict flags & eligibility decisions."""
        objective = objective.lower().strip()
        if objective not in ("engagement", "views"):
            raise ValueError(f"Unsupported objective '{objective}'. Expected 'engagement' or 'views'.")

        risk_tolerance = risk_tolerance.lower().strip()
        max_risk_map = self.eligibility_rules["max_risk_by_tolerance"]
        max_risk_allowed = float(max_risk_map.get(risk_tolerance, max_risk_map["medium"]))
        min_posts = int(self.eligibility_rules["min_historical_posts"])
        min_relevance = float(self.eligibility_rules["min_brand_relevance"])
        excluded_set = {c.strip().upper() for c in (excluded_creators or [])}
        boosts = {k.lower().strip(): float(v) for k, v in (category_focus_boost or {}).items()}

        price_lookup: dict[str, tuple[int, str]] = {}
        for _, row in prices_df.iterrows():
            price_lookup[str(row["creator_id"])] = (
                int(row["estimated_price_inr"]),
                str(row.get("price_source", PRICE_LABEL_SIMULATED)),
            )

        common_ids = sorted(set(intel_predictions.keys()) & set(audit_reports.keys()))
        if not common_ids:
            raise ValueError("No overlapping creators between Influencer Intel and Campaign Auditor.")

        # Compute objective-aligned expected value per ₹1,00,000 (fair to emerging creators!).
        raw_val_per_lakh = []
        for cid in common_ids:
            pred = intel_predictions[cid]
            price_inr, _ = price_lookup.get(cid, (50_000, PRICE_LABEL_SIMULATED))
            metric = pred.predicted_engagement if objective == "engagement" else pred.predicted_views
            raw_val_per_lakh.append(metric / max(price_inr / 100_000.0, 0.01))
        intel_scores = _normalise_0_100(np.asarray(raw_val_per_lakh, dtype=float))

        w = self.weights
        scored_list: list[ScoredCreator] = []

        for idx, cid in enumerate(common_ids):
            pred = intel_predictions[cid]
            audit = audit_reports[cid]
            trend = trend_reports.get(audit.content_category) or trend_reports.get(pred.content_category)
            trend_score = float(trend.trend_score) if trend else 50.0
            momentum_label = trend.momentum_label if trend else "stable"
            trend_conf = trend.confidence if trend else "low"

            price_inr, price_src = price_lookup.get(cid, (50_000, PRICE_LABEL_SIMULATED))
            intel_score = float(intel_scores[idx])
            uncertainty_penalty = float(np.clip(pred.relative_uncertainty * 15.0, 0.0, 100.0))
            insuff_penalty = (
                0.0
                if audit.data_sufficiency == "sufficient"
                else 40.0
                if audit.data_sufficiency == "limited"
                else 85.0
            )

            boost = boosts.get(audit.content_category.lower(), 1.0)
            base_score = (
                w["w_intel"] * intel_score
                + w["w_trend"] * trend_score
                + w["w_relevance"] * audit.brand_relevance_score
                - w["w_risk"] * audit.audit_risk_score
                - w["w_uncertainty"] * uncertainty_penalty
                - w["w_insufficiency"] * insuff_penalty
            )
            composite = float(np.clip(base_score * boost, 0.0, 100.0))

            # Detect genuine inter-agent disagreements.
            conflicts: list[str] = []
            if intel_score >= 65.0 and audit.audit_risk_score >= 55.0:
                conflicts.append(
                    f"Influencer Intel sees strong {objective}/INR ({intel_score:.0f}/100), "
                    f"but Campaign Auditor flags elevated risk ({audit.audit_risk_score:.0f}/100)"
                )
            if trend_score >= 65.0 and audit.brand_relevance_score < 35.0:
                conflicts.append(
                    f"Category trend is strong ({trend_score:.0f}/100), "
                    f"but creator brand relevance is low ({audit.brand_relevance_score:.0f}/100)"
                )
            if intel_score >= 65.0 and trend_score < 40.0:
                conflicts.append(
                    f"Strong creator prediction ({intel_score:.0f}/100) despite softer category momentum ({trend_score:.0f}/100)"
                )

            agent_conflict = len(conflicts) > 0
            conflict_reason = "; ".join(conflicts) if agent_conflict else "Agents broadly aligned."

            # Confidence degrades honestly when agents disagree or history is limited.
            conf_points = {"high": 2, "medium": 1, "low": 0}
            score_c = conf_points.get(pred.confidence, 0) + conf_points.get(trend_conf, 0)
            if audit.data_sufficiency != "sufficient":
                score_c -= 1
            if agent_conflict:
                score_c -= 2

            if score_c >= 3:
                rec_conf = "high"
            elif score_c >= 1:
                rec_conf = "medium"
            else:
                rec_conf = "low"

            # Documented eligibility checks (exclude ONLY for explicit justified rules).
            ineligible_reasons: list[str] = []
            if cid.upper() in excluded_set:
                ineligible_reasons.append("Excluded by marketing manager instruction")
            if audit.post_count < min_posts:
                ineligible_reasons.append(f"Insufficient history (< {min_posts} posts)")
            if audit.brand_relevance_score < min_relevance:
                ineligible_reasons.append(
                    f"Brand relevance {audit.brand_relevance_score:.1f} below minimum ({min_relevance:.1f})"
                )
            if audit.audit_risk_score > max_risk_allowed:
                ineligible_reasons.append(
                    f"Audit risk {audit.audit_risk_score:.1f} exceeds '{risk_tolerance}' tolerance cap ({max_risk_allowed:.0f})"
                )

            eligible = len(ineligible_reasons) == 0
            ineligible_text = "; ".join(ineligible_reasons) if not eligible else ""

            # Decision-support metrics derived strictly from ML outputs & simulated fees.
            cpm_1k_views = float(price_inr / max(pred.predicted_views / 1_000.0, 0.001))
            eng_quality_pct = float(pred.predicted_engagement / max(pred.predicted_views, 1.0) * 100.0)
            rel_label = str(getattr(pred, "reliability_label", "MODERATE"))
            shift_flg = bool(getattr(pred, "shift_flag", False))

            # Deterministic Campaign Verdict (zero LLM invention).
            v_reasons: list[str] = []
            if not eligible:
                verdict = "NOT RECOMMENDED"
                v_reasons.append(ineligible_text)
            elif audit.audit_risk_score >= 65.0:
                verdict = "NOT RECOMMENDED"
                v_reasons.append(f"Elevated audit risk signal ({audit.audit_risk_score:.0f}/100)")
            elif audit.brand_relevance_score < 25.0:
                verdict = "NOT RECOMMENDED"
                v_reasons.append(f"Low brand-content relevance ({audit.brand_relevance_score:.0f}/100)")
            elif audit.data_sufficiency == "insufficient" or rel_label == "INSUFFICIENT_DATA":
                verdict = "NOT RECOMMENDED"
                v_reasons.append("Insufficient historical posts for reliable forecasting")
            elif (
                audit.audit_risk_score < 45.0
                and audit.brand_relevance_score >= 45.0
                and composite >= 45.0
                and not agent_conflict
                and not shift_flg
                and rel_label in ("HIGH", "MODERATE")
            ):
                verdict = "RECOMMENDED"
                v_reasons.append(f"Strong fit (relevance {audit.brand_relevance_score:.0f}/100, composite {composite:.1f}/100)")
                v_reasons.append(f"Low-moderate risk ({audit.audit_risk_score:.0f}/100) & {rel_label.lower()} forecast reliability")
                v_reasons.append(f"Est. ₹{cpm_1k_views:,.0f} per 1K expected views (P10 reach: {pred.views_low_80:,.0f})")
            else:
                verdict = "CONSIDER"
                if agent_conflict:
                    v_reasons.append(conflict_reason)
                if audit.audit_risk_score >= 45.0:
                    v_reasons.append(f"Moderate audit risk ({audit.audit_risk_score:.0f}/100) — review flags")
                if audit.brand_relevance_score < 45.0:
                    v_reasons.append(f"Moderate brand fit ({audit.brand_relevance_score:.0f}/100)")
                if shift_flg:
                    v_reasons.append("Recent metrics fall outside training-range P01–P99 bounds")
                if rel_label == "LOW":
                    v_reasons.append("Wide prediction interval or shorter post history")
                if not v_reasons:
                    v_reasons.append(f"Balanced option (composite {composite:.1f}/100, ₹{cpm_1k_views:,.0f}/1K views)")

            rationale = (
                f"[{verdict}] Composite {composite:.1f}/100 | {objective.title()}/₹1L: {raw_val_per_lakh[idx]:,.0f} | "
                f"Est. CPM: ₹{cpm_1k_views:,.0f} | P10 Views: {pred.views_low_80:,.0f} | "
                f"Trend: {trend_score:.0f} ({momentum_label}) | Relevance: {audit.brand_relevance_score:.0f} | "
                f"Risk: {audit.audit_risk_score:.0f} | Reliability: {rel_label}."
            )
            if agent_conflict:
                rationale += f" Conflict note: {conflict_reason}."

            scored_list.append(
                ScoredCreator(
                    creator_id=cid,
                    content_category=audit.content_category,
                    dominant_format=pred.dominant_format,
                    follower_count_snapshot=pred.follower_count_snapshot,
                    estimated_price_inr=price_inr,
                    price_source=price_src,
                    trend_score=trend_score,
                    momentum_label=momentum_label,
                    trend_confidence=trend_conf,
                    predicted_views=pred.predicted_views,
                    views_low_80=pred.views_low_80,
                    views_high_80=pred.views_high_80,
                    predicted_engagement=pred.predicted_engagement,
                    eng_low_80=pred.eng_low_80,
                    eng_high_80=pred.eng_high_80,
                    delta_views_vs_avg_pct=pred.delta_views_vs_avg_pct,
                    delta_eng_vs_avg_pct=pred.delta_eng_vs_avg_pct,
                    intel_confidence=pred.confidence,
                    relative_uncertainty=pred.relative_uncertainty,
                    value_per_lakh_inr=round(float(raw_val_per_lakh[idx]), 1),
                    audit_risk_score=audit.audit_risk_score,
                    brand_relevance_score=audit.brand_relevance_score,
                    data_sufficiency=audit.data_sufficiency,
                    risk_flags=audit.risk_flags,
                    composite_score=round(composite, 2),
                    recommendation_confidence=rec_conf,
                    agent_conflict=agent_conflict,
                    conflict_reason=conflict_reason,
                    eligible=eligible,
                    ineligibility_reason=ineligible_text,
                    rationale=rationale,
                    verdict=verdict,
                    verdict_reasons=v_reasons,
                    cost_per_1k_expected_views=round(cpm_1k_views, 1),
                    conservative_views_p10=pred.views_low_80,
                    conservative_engagement_p10=pred.eng_low_80,
                    engagement_quality_pct=round(eng_quality_pct, 2),
                    reliability_label=rel_label,
                    shift_flag=shift_flg,
                )
            )

        # Rank eligible creators first by composite score descending.
        scored_list.sort(key=lambda c: (c.eligible, c.composite_score), reverse=True)
        return scored_list
