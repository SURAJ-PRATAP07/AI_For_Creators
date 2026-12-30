"""Configurable constraint definitions for the MILP Budget Optimisation Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from utils.config import DEFAULT_ELIGIBILITY_RULES


@dataclass
class OptimisationConfig:
    """User- and system-configurable constraints passed into PuLP MILP solver."""

    budget_inr: float = 1_000_000.0
    objective: str = "engagement"                # "engagement" | "views"
    max_posts_per_creator: int = 3
    max_budget_share_per_creator: float = float(
        DEFAULT_ELIGIBILITY_RULES["max_budget_share_per_creator"]
    )
    min_distinct_creators: int = 3
    max_category_spend_share: float | None = 0.70  # Prevents 100% spend in one category when feasible
    repeat_post_decay: float = 0.90                # Diminishing return multiplier for 2nd/3rd post
    use_multi_agent_modifier: bool = True          # Ensures Trend + Auditor + Intel all steer MILP
    risk_aversion_lambda: float = 0.0              # >=0: penalise downside spread (pred - low_80)/2
    sponsored_adjustment: float = 1.0              # Optional assumption (e.g. 0.85x for sponsored vs organic)
    risk_tolerance: str = "medium"

    def validate(self) -> None:
        if self.budget_inr <= 0:
            raise ValueError(f"budget_inr must be positive, got {self.budget_inr}.")
        if self.objective not in ("engagement", "views"):
            raise ValueError(f"objective must be 'engagement' or 'views', got '{self.objective}'.")
        if self.max_posts_per_creator < 1:
            raise ValueError("max_posts_per_creator must be >= 1.")
        if not (0.0 < self.max_budget_share_per_creator <= 1.0):
            raise ValueError("max_budget_share_per_creator must be in (0, 1].")
        if not (0.0 < self.repeat_post_decay <= 1.0):
            raise ValueError("repeat_post_decay must be in (0, 1].")
        if self.risk_aversion_lambda < 0.0:
            raise ValueError("risk_aversion_lambda must be >= 0.")
        if not (0.2 <= self.sponsored_adjustment <= 1.5):
            raise ValueError("sponsored_adjustment must be in [0.2, 1.5].")
        if self.max_category_spend_share is not None and not (
            0.0 < self.max_category_spend_share <= 1.0
        ):
            raise ValueError("max_category_spend_share must be in (0, 1] or None.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
