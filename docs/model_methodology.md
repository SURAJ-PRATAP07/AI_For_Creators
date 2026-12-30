# Influencer Intel — Model Methodology & Evaluation Report

**Model Version:** `intel-20261230-1345` *(audited & upgraded)*  
**Trained On:** `1,862` mature real public YouTube posts (`>= 30 days old` at collection) across `56` anonymised creators (`2,739` raw collected before maturity filter).  
**Privacy & Leakage Controls:** `follower_count` and `views_to_followers_ratio_lag` removed from ML features (`32` strictly pre-publication features remain).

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

### Test 2B — Baseline B: Gemini (`gemini-3.5-flash-lite`, JSON Mode, `n = 33/50` random test posts)

| Predictor (`n = 33`, seed `42`, identical `32` features) | MAE (views) | RMSE (views) | Median AE | R² | RMSE `log1p` |
|----------------------------------------------------------|-------------|--------------|-----------|----|--------------|
| **Trained ML (`random_forest`)** | **419,744.56** | **1,687,208.91** | **47,380.12** | **+0.4059** | **0.9426** |
| Baseline A (Recent 5-Post Avg) | 726,726.94 | 2,184,990.37 | 58,699.20 | +0.0037 | 1.4307 |
| Baseline B (`gemini-3.5-flash-lite`) | 798,411.52 | 2,514,561.79 | 48,662.00 | -0.3196 | 1.3212 |

*Trained ML outperformed Gemini by **+47.4% MAE**, **+32.9% RMSE**, **+28.7% `RMSE log1p`**, and **+0.726 R²** on the exact same 33 rows (per-row audit saved in `models/baseline_llm_predictions.csv`; 17/50 sequential API calls failed/timed out and are reported transparently).*

### Generalisation Audit — Seen vs. Unseen Creators in Test Set (`n = 274`)

| Target | Slice | Posts | `MAE` | `RMSE log1p` | `R²` |
|--------|-------|------:|------:|-------------:|-----:|
| **Views** | Seen creators (`23`) | 122 | 710,655.5 | 1.2542 | 0.5576 |
| **Views** | **Unseen creators (`15`)** | 152 | 144,263.4 | **1.2179** | 0.2252 |
| **Engagement** | Seen creators (`23`) | 122 | 13,803.7 | 1.3511 | 0.3645 |
| **Engagement** | **Unseen creators (`15`)** | 152 | 2,104.4 | 1.3734 | **0.4010** |

### Test 3 — 80% Split-Conformal Prediction Interval Coverage (`±95%` Binomial Margin)

| Target | Nominal | Empirical Coverage | Error | 95% Binomial CI | `n` |
|--------|---------|-------------------:|------:|----------------:|----:|
| **Views** | 80.0% | **78.8%** | -1.2% | ±4.8% | 274 |
| **Engagement** | 80.0% | **76.6%** | -3.4% | ±5.0% | 274 |

*Both nominal 80.0% targets lie comfortably inside their 95% binomial confidence intervals.*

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

- **`model_rf`:** **3/6** wins vs. `most_followed` (**3/3** in the latest full-history windows; avg `-1.84%` overall due to the `2026-09-14` early-history viral spike in `most_followed`), **3/6** vs. `recent_average` (`-0.02%`).
- **`model_hgb`:** **4/6** wins vs. `most_followed` (avg **`+3.35%`** / ₹1L), **2/6** wins vs. `recent_average` (avg **`+5.83%`** / ₹1L).
- *Honest takeaway: Under strict view-only simulated fees and equal `k=5` picks, edge over baselines is modest and strengthens as historical depth increases (latest 3 windows: RF beats Most-Followed 3/3 times).*

---

## 4. Honest Limitations
1. Public YouTube API v3 omits `shares`, so engagement = `likes + comments`.
2. Historical sponsored vs. organic videos cannot be separated from public API data (mitigated via optional user-configurable `sponsored_adjustment` factor in Screen 3).
3. Audience overlap cannot be computed without viewer-level IDs (platform restriction).
4. Heavy-tailed viral uploads create window-to-window variance in short rolling backtests.
5. `17/50` sequential Gemini Baseline B calls failed/timed out (likely free-tier rate limits); exact 33 parsed predictions are saved for audit.
