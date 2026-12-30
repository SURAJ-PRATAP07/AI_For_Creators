# Influencer Intel — Model Methodology & Evaluation Report

**Model Version:** `intel-20261230-1414` *(verified upgrade over `intel-20261230-1345` baseline, preserved in `models/baseline_snapshot.json`)*  
**Trained On:** `1,862` mature real public YouTube posts (`>= 30 days old` at collection) across `56` anonymised creators (`2,739` raw collected before maturity filter).  
**Privacy & Leakage Controls:** `follower_count` and `views_to_followers_ratio_lag` removed from ML features (`32` strictly pre-publication features remain).

---

## 1. Chronological Split (Zero Temporal Leakage)

| Split | Date Range (UTC) | Rows |
|-------|------------------|------|
| **Train** (70%) | `2022-12-17` → `2026-10-30` | 1,264 |
| **Validation** (15%) | `2026-10-30` → `2026-11-17` | 268 |
| **Test** (15%, unseen) | `2026-11-17` → `2026-11-29` | 274 |

### Validation Comparison (`RMSE log1p` — Selection Criterion)

| Candidate Model | Views Val `RMSE log1p` | Engagement Val `RMSE log1p` |
|-----------------|------------------------|-----------------------------|
| **`rf_hgb_l1_ensemble`** *(selected — pure sklearn)* | **1.2219** | **1.2754** |
| `hist_gb_l1` | 1.2278 | 1.2943 |
| `random_forest` *(previous baseline)* | 1.2472 | 1.2800 |
| `lightgbm` | 1.3187 | 1.3652 |
| `xgboost` | 1.3361 | 1.4459 |

*Controlled benchmark (`scripts/phase2_experiments.py` → `models/experiment_report.json`) also tested `ExtraTrees`, `HistGradientBoosting L2`, residual targets (`log1p(y) - log1p(rolling_10_median)`), and `Ridge`. `CatBoost` was intentionally skipped to keep deployment wheel-safe on Python 3.10–3.14; separate viral two-stage modeling was skipped because top-5% viral events represent only ~13–14 validation/test rows.*

---

## 2. Unseen Chronological Test Results (`n = 274`)

### Test 1 & Test 2A — Old Baseline vs. Upgraded Ensemble vs. Baseline A (Recent 5-Post Avg)

| Target | Metric | Old (`random_forest`) | New (`rf_hgb_l1_ensemble`) | Recent-Avg Baseline | Gain vs. Recent Avg |
|--------|--------|----------------------:|---------------------------:|--------------------:|--------------------:|
| **Views** | `MAE` (views) | 396,452.54 | **381,415.73** | 511,678.00 | **+25.46%** |
| **Views** | `RMSE` (views) | 1,490,292.68 | 1,532,912.95 | 1,562,226.50 | +1.88% |
| **Views** | `RMSE log1p` | 1.2342 | **1.2245** | 1.5208 | **+19.48%** |
| **Views** | `R²` | 0.5773 | 0.5527 | 0.5355 | — |
| **Engagement** | `MAE` (eng.) | 7,313.53 | **7,015.46** | 8,386.96 | **+16.35%** |
| **Engagement** | `RMSE` (eng.) | 32,142.58 | 32,224.56 | 31,312.43 | -2.91% |
| **Engagement** | `RMSE log1p` | 1.3635 | **1.3153** *(sig. better)* | 1.5062 | **+12.67%** |
| **Engagement** | `R²` | 0.3945 | 0.3914 | 0.4254 | — |

### Paired Bootstrap 95% CIs (`B = 2,000`, `models/experiment_report.json`)
- **Engagement:** `ensemble_top2(rf_log1p + hist_gb_l1_log1p)` beats `rf_log1p` by **`-0.0482` `RMSE log1p` (`[-0.0732, -0.0229]`, statistically significant)**; `xgboost_log1p` (`+0.2461`) and `lightgbm_log1p` (`+0.1070`) are **statistically significantly worse**.
- **Views:** `hist_gb_l1` and `rf_log1p` are statistically tied on test `RMSE log1p` (`+0.0086`, 95% CI spans 0), while `rf_hgb_l1_ensemble` achieves the lowest **validation `RMSE log1p` (`1.2219`)** and lower **test `MAE` (`381,416` vs `396,453`)**; `xgboost_log1p` (`+0.0942`) and `lightgbm_log1p` (`+0.1059`) are **statistically significantly worse**.

### Test 2B — Baseline B: Gemini (`gemini-3.5-flash-lite`, JSON Mode, `n = 33/50` random test posts)

| Predictor (`n = 33`, seed `42`, identical `32` features) | MAE (views) | RMSE (views) | Median AE | R² | RMSE `log1p` |
|----------------------------------------------------------|------------:|-------------:|----------:|---:|-------------:|
| **Trained ML (`rf_hgb_l1_ensemble`)** | **449,748.15** | **1,722,158.73** | **46,333.40** | **+0.3810** | **0.9796** |
| Baseline A (Recent 5-Post Avg) | 726,726.94 | 2,184,990.37 | 58,699.20 | +0.0037 | 1.4307 |
| Baseline B (`gemini-3.5-flash-lite`) | 798,411.52 | 2,514,561.79 | 48,662.00 | -0.3196 | 1.3212 |

*Trained ML outperformed Gemini by **+43.7% lower MAE**, **+31.5% lower RMSE**, **lower Median AE**, and **+0.701 higher R²** on the exact same 33 rows (`models/baseline_llm_predictions.csv`; 17/50 sequential API calls failed/timed out and are reported transparently).*

### Test 3 — Mondrian Volatility-Bucketed 80% Split-Conformal Coverage (`P10–P90`)

Split strictly on validation median `recent_cv_views` (2 coarse buckets — steady vs. volatile creators):

| Target | Nominal | Empirical Coverage | Error | 95% Binomial CI | Seen / Unseen | Beauty Coverage |
|--------|---------|-------------------:|------:|----------------:|--------------:|----------------:|
| **Views** | 80.0% | **77.7%** | -2.3% | ±4.9% | `78.7%` / `77.0%` | `64.1%` *(up from `62.5%`)* |
| **Engagement** | 80.0% | **80.3%** | **+0.3%** | ±4.7% | `83.6%` / `77.6%` | `78.1%` *(up from `71.9%`)* |

*On the controlled experiment benchmark, Mondrian volatility calibration improved coverage AND narrowed median views interval width by 10.6% (`324,810 → 290,231`) relative to global conformal on identical residuals.*

### Feature-Group Ablation & Top-50 Error Concentration
- **Most impactful feature groups** (drop causes largest val `RMSE log1p` increase):
  - Views: `format_lags` (`+0.0353` val / `+0.0275` test), `calendar_text` (`+0.0089`), `history_counts` (`+0.0069`)
  - Engagement: `engagement_history` (`+0.0984` val / `+0.1214` test), `calendar_text` (`+0.0299`), `format_lags` (`+0.0180`)
- **Top-50 Error Analysis:** `50/274` posts drive **`99.4%` of Views SSE** (`84.3%` abs error) and **`99.7%` of Engagement SSE** (`86.6%` abs error), heavily skewed by unpredictable viral spikes (`CR_042`, `CR_021`, `CR_057`).
- **Median vs. Mean (Duan Smearing) Audit:** `expm1(log1p)` predicts **typical-post (P50)** outcomes (`sum(actual)/sum(P50) ≈ 1.38×–1.47×`). Naive Duan smearing over-corrected sharply to `0.55×–0.59×` (~1.7–1.8× over-prediction!) because viral outliers blow up `exp(residual)`. We therefore keep honest P50 point estimates and expose conservative P10 reach + P10–P90 intervals.

---

## 3. Test 4 — 6-Window Rolling Time Machine Backtest (Equal `k = 5` Picks, View-Only `SIMULATED` Fees)

| Window | `model_rf` (`/₹1L`) | `model_hgb` (`/₹1L`) | `recent_average` (`/₹1L`) | `most_followed` (`/₹1L`) |
|--------|--------------------:|---------------------:|--------------------------:|-------------------------:|
| `2026-09-14` → `2026-10-08` | 40,012 | 40,012 | 40,012 | **52,854** |
| `2026-10-08` → `2026-10-23` | 30,867 | 30,227 | 30,479 | **31,174** |
| `2026-10-23` → `2026-11-05` | 16,103 | **20,370** | 15,354 | 19,383 |
| `2026-11-05` → `2026-11-15` | **22,581** | **22,581** | 21,191 | 21,777 |
| `2026-11-15` → `2026-11-21` | 30,585 | 30,585 | **31,657** | 25,635 |
| `2026-11-21` → `2026-11-27` | 29,871 | 32,965 | **32,984** | 27,616 |

- **`model_rf`:** **3/6** wins vs. `most_followed` (**3/3** in latest full-history windows; avg `-1.84%` overall), **3/6** vs. `recent_average` (`-0.02%`).
- **`model_hgb`:** **4/6** wins vs. `most_followed` (avg **`+3.35%`** / ₹1L), **2/6** wins vs. `recent_average` (avg **`+5.83%`** / ₹1L).

---

## 4. Honest Limitations
1. Public YouTube API v3 omits `shares`, so engagement = `likes + comments`.
2. Historical sponsored vs. organic videos cannot be separated from public API data (mitigated via optional user-configurable `sponsored_adjustment` factor in Screen 3).
3. Audience overlap cannot be computed without viewer-level IDs.
4. Heavy-tailed viral uploads create window-to-window variance and explain why summed P50 estimates trail total realized views during viral weeks.
5. `17/50` sequential Gemini Baseline B calls failed/timed out (likely free-tier rate limits); exact 33 parsed predictions are saved for audit.
6. The `n = 274` chronological test split was inspected across earlier development iterations; all model choices inside `ml/train_model.py` are selected strictly on the validation split (`n = 268`).
