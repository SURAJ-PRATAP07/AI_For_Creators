"""Sensitivity analysis ("What would change my mind?") for optimised campaign plans.

Re-solves the exact active MILP formulation while making one creator's predicted
performance worse or its fee higher, returning both the threshold step AND the
replacement creator(s) that enter the plan when the challenged creator drops out.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agents.conflict_resolver import ScoredCreator
from optimisation.budget_optimizer import optimise_campaign_budget
from optimisation.constraints import OptimisationConfig


def _selected_ids(scored: list[ScoredCreator], config: OptimisationConfig) -> set[str]:
    plan = optimise_campaign_budget(scored, config)
    return {c.creator_id for c in plan.selected_creators}


def breaking_point(
    scored: list[ScoredCreator],
    config: OptimisationConfig,
    cid: str,
) -> dict[str, Any]:
    """Find smallest tested prediction drop % and fee rise % that removes `cid`."""
    base_ids = _selected_ids(scored, config)

    def _first(change, steps):
        for s in steps:
            trial = [change(c, s) if c.creator_id == cid else c for c in scored]
            new_ids = _selected_ids(trial, config)
            if cid not in new_ids:
                replacements = sorted(new_ids - base_ids)
                return s, replacements
        return None, []

    drop_pct, drop_repl = _first(
        lambda c, s: replace(
            c,
            predicted_engagement=c.predicted_engagement * (1 - s / 100),
            predicted_views=c.predicted_views * (1 - s / 100),
        ),
        range(10, 100, 10),
    )
    rise_pct, rise_repl = _first(
        lambda c, s: replace(c, estimated_price_inr=int(c.estimated_price_inr * (1 + s / 100))),
        (10, 25, 50, 100, 200),
    )

    return {
        "creator_id": cid,
        "prediction_drop_pct": drop_pct,
        "drop_replacements": drop_repl,
        "fee_rise_pct": rise_pct,
        "rise_replacements": rise_repl,
    }
