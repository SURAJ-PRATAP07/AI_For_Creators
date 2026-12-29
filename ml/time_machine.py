"""Fair backtest: train only on the past, give every strategy the same number of picks."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ml.preprocessing import generate_simulated_creator_prices

FEATURES = ["prior_post_count", "lag_1_views", "lag_1_likes", "lag_1_engagement",
            "lag_1_engagement_rate", "rolling_5_mean_engagement", "rolling_10_median_engagement",
            "rolling_5_median_views", "rolling_10_median_views", "recent_cv_views"]
CUTOFFS = (0.6, 0.7, 0.8, 0.9)


def _pick(table, score, k, budget):
    """Best-ranked k creators that fit the budget while leaving room for the remaining picks."""
    chosen, spent = [], 0
    cheap = table["price"].sort_values()
    for cid, row in table.sort_values(score, ascending=False).iterrows():
        left = k - len(chosen) - 1
        if spent + row.price + cheap.drop([*chosen, cid]).head(left).sum() <= budget:
            chosen.append(cid)
            spent += row.price
        if len(chosen) == k:
            break
    return chosen, int(spent)


def run_time_machine(features, unified, q, budget=1_000_000, k=5):
    f = features.assign(post_date=pd.to_datetime(features["post_date"], utc=True))
    f = f[f["prior_post_count"] >= 5].sort_values("post_date")
    start = f["post_date"].quantile(q)
    end = f["post_date"].quantile(min(q + 0.1, 1.0))
    past = f[f.post_date < start]
    window = f[(f.post_date >= start) & (f.post_date <= end)]
    base = lambda d: np.log1p(d["rolling_10_median_engagement"])
    model = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=150,
                                          learning_rate=0.03, max_leaf_nodes=15, random_state=42)
    model.fit(past[FEATURES], np.log1p(past["target_engagement"]) - base(past))
    # The first row in the window only has lag features from before the cutoff.
    t = window.groupby("creator_id").first()
    prices = generate_simulated_creator_prices(unified, cutoff_date=start).set_index("creator_id")
    t = t.join(prices[["estimated_price_inr", "follower_count_snapshot"]], how="inner")
    t["price"] = t["estimated_price_inr"]
    t["model"] = np.expm1(base(t) + model.predict(t[FEATURES])) / t.price
    t["recent_average"] = t["rolling_5_mean_engagement"] / t.price
    t["most_followed"] = t["follower_count_snapshot"]
    real = window.groupby("creator_id")["target_engagement"].mean()
    out = {}
    for name in ("model", "recent_average", "most_followed"):
        ids, spent = _pick(t, name, k, budget)
        total = float(real.reindex(ids).sum())
        out[name] = {"picks": ids, "spend_inr": spent, "engagement": round(total),
                     "per_lakh": round(total / max(spent, 1) * 1e5)}
    return {"cutoff": str(start.date()), "window_end": str(end.date()), "strategies": out}
