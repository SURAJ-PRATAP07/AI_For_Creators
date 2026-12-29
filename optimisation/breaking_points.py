"""What would change the plan? Re-solve with one creator's inputs made worse."""
from dataclasses import replace
from optimisation.budget_optimizer import optimise_campaign_budget


def _kept(scored, config, cid):
    return any(c.creator_id == cid for c in optimise_campaign_budget(scored, config).selected_creators)


def breaking_point(scored, config, cid):
    """Smallest tested drop in prediction, and fee rise, that removes a pick."""
    def first(change, steps):
        for s in steps:
            trial = [change(c, s) if c.creator_id == cid else c for c in scored]
            if not _kept(trial, config, cid):
                return s
        return None
    drop = first(lambda c, s: replace(c, predicted_engagement=c.predicted_engagement * (1 - s / 100),
                                      predicted_views=c.predicted_views * (1 - s / 100)), range(10, 100, 10))
    rise = first(lambda c, s: replace(c, estimated_price_inr=int(c.estimated_price_inr * (1 + s / 100))),
                 (10, 25, 50, 100, 200))
    return {"creator_id": cid, "prediction_drop_pct": drop, "fee_rise_pct": rise}
