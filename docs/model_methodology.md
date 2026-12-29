> Figures below predate the privacy and maturity fixes. See README for current results.

# Influencer Intel — Model Methodology & Evaluation Report

**Model Version:** `intel-20261229-0532`  
**Trained On:** 2,739 real public YouTube posts across 58 anonymised creators (`CR_001`–`CR_058`).  
**Sources:** YouTube Data API v3 (`docs/data_sources.md`).

---

## 1. Chronological Split (Zero Temporal Leakage)

| Split | Date Range (UTC) | Rows |
|-------|------------------|------|
| **Train** (70%) | `2022-12-17` → `2026-12-01` | 1,876 |
| **Validation** (15%) | `2026-12-01` → `2026-12-15` | 402 |
| **Test** (15%, unseen) | `2026-12-15` → `2026-12-29` | 403 |

*(First post per creator excluded from evaluation rows so every post has `prior_post_count >= 1`.)*

Every lagged/rolling statistic uses `.shift(1)` inside each creator group (and `(creator_id, content_format)` for format-specific Shorts vs. long-form histories). Verified by automated future-target perturbation test (`tests/test_phase1_leakage.py`).

---

## 2. Target Transform, Features & Model Selection

- **Targets:** `log1p(views)` and `log1p(engagement)` (`likes + comments`), inverted with `expm1` at inference.
- **Features:** 34 strictly pre-publication features (32 numeric + 2 categorical: `content_category`, `content_format`). Key domain addition: format-specific rolling histories (`short` median = 25,454 views vs. `video` median = 69,084 views).
- **Selection Rule:** Lowest chronological **validation** `RMSE (log1p)`. Test set was never used for model selection or calibration.

### Validation Comparison (`RMSE log1p`)

| Candidate Model | Views Val `RMSE log1p` | Engagement Val `RMSE log1p` |
|-----------------|------------------------|-----------------------------|
| `random_forest` *(selected)* | **1.2392** | **1.2374** |
| `lightgbm` | 1.2526 | 1.2761 |
| `xgboost` | 1.2569 | 1.2669 |

---

## 3. Unseen Chronological Test Results (`n = 403`)

### Test 1 & Test 2 — Model vs. Baseline A (Creator Recent 5-Post Average)

| Target | Metric | Trained Model (`random_forest`) | Baseline A (Recent Avg) | Change |
|--------|--------|----------------------------------|-------------------------|--------|
| **Views** | `RMSE log1p` | **1.2425** | 1.3388 | **+7.19%** |
| **Views** | `MAE` (views) | 208,957.63 | 205,900.13 | -1.48% |
| **Views** | `RMSE` (views) | 578,663.07 | 460,419.36 | -25.68% |
| **Views** | `R²` | **0.4623** | — | — |
| **Engagement** | `MAE` (eng.) | **4,259.63** | 4,839.24 | **+11.98%** |
| **Engagement** | `RMSE log1p` | **1.1130** | 1.2379 | **+10.09%** |
| **Engagement** | `RMSE` (eng.) | 13,744.45 | 11,759.97 | -16.88% |
| **Engagement** | `R²` | -0.1610 | — | — |

### Test 2B — Baseline B: Trained ML vs. Gemini (`gemini-3.5-flash-lite`) vs. Recent Avg (`n = 25` identical unseen test posts)

| Predictor (`n = 25`, identical pre-pub info) | MAE (views) | RMSE (views) | Median AE | R² | RMSE `log1p` |
|----------------------------------------------|-------------|--------------|-----------|----|--------------|
| **Trained ML (`random_forest`)** | **108,397.99** | **179,238.04** | **23,266.13** | **0.5452** | **0.9438** |
| Baseline B (`gemini-3.5-flash-lite`, 0 parse fails) | 134,213.52 | 208,109.76 | 38,103.00 | 0.3868 | 1.0509 |
| Baseline A (Recent 5-Post Average) | 138,544.67 | 233,697.38 | 35,395.60 | 0.2268 | 1.1029 |

*Trained ML outperformed Gemini (`+19.2%` lower MAE, `+13.9%` lower RMSE, `+0.158` higher R², `+10.2%` lower `RMSE log1p`) and Recent Avg (`+21.8%` lower MAE, `+23.3%` lower RMSE, `+0.318` higher R²).*

### Test 3 — 80% Prediction Interval Calibration (Split-Conformal on Val Residuals)

| Target | Nominal | Empirical Test Coverage | Calibration Error | Test Posts (`n`) |
|--------|---------|-------------------------|-------------------|------------------|
| **Views** | 80.0% | **80.9%** | **+0.9%** | 403 |
| **Engagement** | 80.0% | **83.1%** | **+3.1%** | 403 |

### Top 5 Features

- **Views:** `rolling_10_median_views` (45.9%), `fmt_rolling_5_median_views` (14.9%), `rolling_10_median_engagement` (10.5%), `rolling_5_median_views` (5.7%), `fmt_rolling_5_mean_views` (2.0%).
- **Engagement:** `rolling_10_median_engagement` (63.5%), `lag_1_engagement` (10.2%), `fmt_rolling_5_mean_engagement` (3.1%), `lag_1_likes` (2.3%), `rolling_5_mean_engagement` (1.7%).

---

## 4. Honest Limitations

1. `follower_count` is a collection-time subscriber snapshot rather than historical per-post subscriber count.
2. Public YouTube Data API v3 omits `shares`, so engagement equals `likes + comments`.
3. Heavy-tailed viral uploads (max 56.4M views vs. 35.6k median) penalise original-scale RMSE and engagement `R²`, even when log-scale ranking and MAE improve decisively.
4. Predictions reflect historical organic posts; paid/sponsored brand integrations may perform differently.
5. Baseline B (LLM predictor) was evaluated on a 25-post chronological test subset due to API call cost/latency; full-set metrics are reported for Trained ML and Baseline A (`n = 403`).
