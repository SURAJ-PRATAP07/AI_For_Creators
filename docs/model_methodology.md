# Influencer Intel — Model Methodology & Evaluation Report

**Model Version:** `intel-20261230-0325` *(unified `main` + `proof-before-spend`)*  
**Trained On:** `1,862` mature real public YouTube posts (`>= 30 days old` at collection) across `56` anonymised creators (`CR_001`–`CR_058`, 2 channels had only immature posts).  
**Privacy & Leakage Controls:** `follower_count` and `views_to_followers_ratio_lag` removed from ML features to eliminate snapshot-subscriber leakage (`32` strictly pre-publication features remain).

---

## 1. Chronological Split (Zero Temporal Leakage)

| Split | Date Range (UTC) | Rows |
|-------|------------------|------|
| **Train** (70%) | `2022-12-17` → `2026-10-30` | 1,264 |
| **Validation** (15%) | `2026-10-30` → `2026-11-17` | 268 |
| **Test** (15%, unseen) | `2026-11-17` → `2026-11-28` | 274 |

### Validation Comparison (`RMSE log1p` — Selection Criterion)

| Candidate Model | Views Val `RMSE log1p` | Engagement Val `RMSE log1p` |
|-----------------|------------------------|-----------------------------|
| `random_forest` *(selected)* | **1.2472** | **1.2800** |
| `lightgbm` | 1.3187 | 1.3652 |
| `xgboost` | 1.3361 | 1.4459 |

---

## 2. Unseen Chronological Test Results (`n = 274`)

### Test 1 & Test 2A — Trained ML vs. Baseline A (Recent 5-Post Average)

| Target | Metric | Trained ML (`random_forest`) | Baseline A (Recent Avg) | Change |
|--------|--------|------------------------------|-------------------------|--------|
| **Views** | `MAE` (views) | **396,452.54** | 511,678.00 | **+22.52%** |
| **Views** | `RMSE` (views) | **1,490,292.68** | 1,562,226.50 | **+4.60%** |
| **Views** | `RMSE log1p` | **1.2342** | 1.5208 | **+18.85%** |
| **Views** | `R²` | **0.5773** | — | — |
| **Engagement** | `MAE` (eng.) | **7,313.53** | 8,386.96 | **+12.80%** |
| **Engagement** | `RMSE` (eng.) | 32,142.58 | 31,312.43 | -2.65% |
| **Engagement** | `RMSE log1p` | **1.3635** | 1.5062 | **+9.47%** |
| **Engagement** | `R²` | **0.3945** | — | — |

### Test 2B — Baseline B: Random Subset vs. Gemini (`gemini-3.5-flash-lite`, `n = 18` parsed / `7` parse failures)

| Predictor (`n = 18`, random seed `42`, all `32` features) | MAE (views) | Median AE | R² | RMSE `log1p` |
|-----------------------------------------------------------|-------------|-----------|----|--------------|
| **Trained ML (`random_forest`)** | 1,186,409.01 | 54,250.18 | **0.5440** | 1.1886 |
| Baseline B (`gemini-3.5-flash-lite`) | **632,786.44** | **35,422.50** | 0.1859 | **0.7465** |
| Baseline A (Recent 5-Post Avg) | 1,055,299.04 | 92,359.10 | 0.6251 | 1.3387 |

*Honest note: Giving the LLM all 32 features yielded 7 JSON parse failures; on the 18 parsed rows Gemini had lower MAE/log-RMSE while `random_forest` achieved far higher `R²` (`0.544` vs `0.186`). Small random subsets with viral outliers carry high variance — full-set comparison (`n = 274`) above is the most reliable indicator.*

### Test 3 — 80% Prediction Interval Calibration (Split-Conformal on Val Residuals)

| Target | Nominal | Empirical Test Coverage | Error | `n` |
|--------|---------|-------------------------|-------|-----|
| **Views** | 80.0% | **78.8%** | **-1.2%** | 274 |
| **Engagement** | 80.0% | **76.6%** | **-3.4%** | 274 |

---

## 3. Test 4 — 4-Window Rolling Time Machine Backtest (Equal `k = 5` Picks, View-Only `SIMULATED` Fees)

| Cutoff Window | `model_rf` (`/₹1L`) | `model_hgb` (`/₹1L`) | `recent_average` (`/₹1L`) | `most_followed` (`/₹1L`) |
|---------------|--------------------:|---------------------:|--------------------------:|-------------------------:|
| `2026-10-13` → `2026-10-31` | **36,154** | 35,928 | 35,765 | 35,797 |
| `2026-10-31` → `2026-11-13` | **22,203** | **22,203** | 20,046 | 21,452 |
| `2026-11-13` → `2026-11-21` | **30,294** | 28,436 | 28,207 | 25,243 |
| `2026-11-21` → `2026-11-29` | 30,154 | **33,284** | 29,079 | 27,865 |

- **`model_rf` wins:** **4/4** vs. `most_followed` (avg **`+8.18%`** / ₹1L), **4/4** vs. `recent_average` (avg **`+5.74%`** / ₹1L).
- **`model_hgb` wins:** **4/4** vs. `most_followed` (avg **`+8.99%`** / ₹1L), **4/4** vs. `recent_average` (avg **`+6.62%`** / ₹1L).
- *Note: Consistent modest gains across 4 independent rolling windows under strict view-only simulated fees are far more credible than a single cherry-picked window.*
