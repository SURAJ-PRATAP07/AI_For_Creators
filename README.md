# AI_For_Creators — SPEND IT RIGHT

**EnCode 2027 – Code to Innovate Hackathon** (in association with **Live2.ai**)  
*Designing an AI-Native Way to Plan Creator Campaigns.*

An AI-native marketing campaign planning co-pilot built on **real public YouTube data**, a **team-trained leak-free ML predictor** with calibrated 80% intervals, **3 specialist AI agents**, **multi-agent conflict resolution**, **PuLP MILP budget optimisation**, **sensitivity breaking points**, a **4-window rolling Time Machine backtest**, and a **6-screen Streamlit SaaS app**.

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md), [`docs/system_architecture.md`](docs/system_architecture.md), [`docs/data_sources.md`](docs/data_sources.md), and [`docs/model_methodology.md`](docs/model_methodology.md).

---

## Quick Start

```bash
git clone https://github.com/SURAJ-PRATAP07/AI_For_Creators.git
cd AI_For_Creators
pip install -r requirements.txt
# Copy .env.example -> .env and add your own YOUTUBE_API_KEY / GEMINI_API_KEY
streamlit run Home.py
```

### Run Any Phase or Test Independently

```bash
python -m pytest -v                        # 19 automated tests (incl. leakage, privacy, Time Machine, breaking points)
python scripts/phase1_build_dataset.py     # Phase 1: Privacy-safe mature dataset + 32 leak-free features
python scripts/phase2_train_evaluate.py    # Phase 2: Train, calibrate & evaluate Influencer Intel (+ --run-llm-baseline)
python scripts/phase3_run_agents.py        # Phase 3: 3 specialist agents + Conflict Resolver
python scripts/phase4_run_optimisation.py  # Phase 4: Dynamic MILP scenarios (₹10L, ₹6L, views, low-risk)
python scripts/phase4_backtest.py          # Test 4: 4-window rolling Time Machine backtest
```

---

## Verified Current Results (`intel-20261230-0325`)

- **Dataset:** `1,862` mature real YouTube posts (`>= 30 days old` at collection) across `56` anonymised creators, `32` strictly pre-publication features (`follower_count` removed to eliminate snapshot leakage).
- **Test 1 & 2A — Chronological Holdout (`n = 274` unseen posts):**
  - **Views:** `MAE = 396,453` (**+22.52%** vs. Recent Avg), `RMSE = 1.49M` (**+4.60%**), `RMSE log1p = 1.2342` (**+18.85%**), **`R² = 0.5773`**.
  - **Engagement:** `MAE = 7,314` (**+12.80%** vs. Recent Avg), `RMSE log1p = 1.3635` (**+9.47%**), **`R² = 0.3945`**.
- **Test 2B — Baseline B vs. Gemini (`gemini-3.5-flash-lite`, `n = 18` parsed / `7` parse fails, random seed `42`):**
  - Full details reported honestly in [`docs/model_methodology.md`](docs/model_methodology.md) (`random_forest` `R² = 0.544` vs. Gemini `0.186`; Gemini lower MAE on the 18 parsed rows).
- **Test 3 — 80% Split-Conformal Prediction Interval Coverage:**
  - **Views:** **`78.8%`** (err `-1.2%`) · **Engagement:** **`76.6%`** (err `-3.4%`).
- **Test 4 — 4-Window Rolling Time Machine (`k = 5` equal picks, strict view-only `SIMULATED` fees):**

| Cutoff | `model_rf` (`/₹1L`) | `model_hgb` (`/₹1L`) | `recent_average` (`/₹1L`) | `most_followed` (`/₹1L`) |
|--------|--------------------:|---------------------:|--------------------------:|-------------------------:|
| `2026-10-13` | **36,154** | 35,928 | 35,765 | 35,797 |
| `2026-10-31` | **22,203** | **22,203** | 20,046 | 21,452 |
| `2026-11-13` | **30,294** | 28,436 | 28,207 | 25,243 |
| `2026-11-21` | 30,154 | **33,284** | 29,079 | 27,865 |

  - **`model_rf`:** won **4/4** windows vs. `most_followed` (**avg `+8.18%`**) and **4/4** vs. `recent_average` (**avg `+5.74%`**).
  - **`model_hgb`:** won **4/4** windows vs. `most_followed` (**avg `+8.99%`**) and **4/4** vs. `recent_average` (**avg `+6.62%`**).
- **Note:** All creator fees are explicitly labelled **`SIMULATED`** benchmark estimates in INR. Counts reflect totals recorded at collection time.

---

## Streamlit Community Cloud Deployment
1. Repo: `SURAJ-PRATAP07/AI_For_Creators`, branch `main`, main file `Home.py`, **Python `3.11`**.
2. Add Secrets under **Manage app → Settings → Secrets**:
   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your_key_here"
   ```
