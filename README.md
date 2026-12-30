# AI_For_Creators — SPEND IT RIGHT

**EnCode 2027 – Code to Innovate Hackathon** (in association with **Live2.ai**)  
*Designing an AI-Native Way to Plan Creator Campaigns.*

An AI-native marketing campaign planning co-pilot built on **real public YouTube data**, a **team-trained leak-free ML predictor** with calibrated 80% intervals, **3 specialist AI agents**, **multi-agent conflict resolution**, **risk-adjusted PuLP MILP budget optimisation**, **RSS campaign uncertainty bands**, **breaking-point sensitivity analysis**, a **6-window rolling Time Machine backtest**, and a **6-screen Streamlit SaaS app** with **multi-turn grounded Co-Pilot**.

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
python -m pytest -v                        # Full automated test suite
python scripts/phase1_build_dataset.py     # Phase 1: Privacy-safe mature dataset + 32 leak-free features
python scripts/phase2_train_evaluate.py    # Phase 2: Train, calibrate & evaluate Influencer Intel (+ --run-llm-baseline)
python scripts/phase3_run_agents.py        # Phase 3: 3 specialist agents + Conflict Resolver
python scripts/phase4_run_optimisation.py  # Phase 4: Dynamic MILP scenarios (₹10L, ₹6L, views, low-risk)
python scripts/phase4_backtest.py          # Test 4: 6-window rolling Time Machine backtest
```

---

## Verified Current Results (`intel-20261230-1345`)

- **Dataset:** `1,862` mature real YouTube posts (`>= 30 days old` at collection; `2,739` raw collected) across `56` anonymised creators, `32` strictly pre-publication features (`follower_count` removed to eliminate snapshot leakage).
- **Test 1 & 2A — Full Chronological Holdout (`n = 274` unseen posts):**
  - **Views:** `MAE = 396,453` (**+22.52%** vs. Recent Avg), `RMSE = 1.49M` (**+4.60%**), `RMSE log1p = 1.2342` (**+18.85%**), **`R² = 0.5773`**.
  - **Engagement:** `MAE = 7,314` (**+12.80%** vs. Recent Avg), `RMSE log1p = 1.3635` (**+9.47%**), **`R² = 0.3945`**.
- **Test 2B — Baseline B vs. Gemini (`gemini-3.5-flash-lite`, JSON mode, `n = 33/50` random test posts):**
  - **Trained ML (`random_forest`):** **`MAE = 419,745`**, **`R² = +0.4059`**, **`RMSE log1p = 0.9426`**
  - **Recent 5-Post Avg:** `MAE = 726,727`, `R² = +0.0037`, `RMSE log1p = 1.4307`
  - **Gemini (`gemini-3.5-flash-lite`):** `MAE = 798,412`, `R² = -0.3196`, `RMSE log1p = 1.3212`
  - **ML beat Gemini by `+47.4%` lower MAE and `+0.726` higher R²** *(17/50 API/parse failures reported transparently; rows saved in `models/baseline_llm_predictions.csv`).*
- **Test 3 — 80% Split-Conformal Coverage:** Views **`78.8% ± 4.8%`**, Engagement **`76.6% ± 5.0%`** (both 95% binomial CIs contain 80.0%).
- **Generalisation Audit:** Unseen creators (`15` creators, `152` posts) achieve `RMSE log1p = 1.2179` (views) and `R² = 0.4010` (engagement).
- **Test 4 — 6-Window Rolling Time Machine (`k = 5` equal picks, strict view-only `SIMULATED` fees):**
  - **`model_hgb`:** **4/6 wins** vs. `most_followed` (**avg `+3.35%`** / ₹1L), avg **`+5.83%`** vs. `recent_average`.
  - **`model_rf`:** **3/6 wins** vs. `most_followed` overall (**3/3 wins** in latest full-history windows; see full table in [`docs/model_methodology.md`](docs/model_methodology.md)).
- **Note:** All creator fees are explicitly labelled **`SIMULATED`** benchmark estimates in INR. Counts reflect totals recorded at collection time.

---

## Streamlit Community Cloud Deployment
- Repo: `SURAJ-PRATAP07/AI_For_Creators`, branch `main`, main file `Home.py` (wheel-friendly `requirements.txt` for Python 3.10–3.14).
- Add Secrets under **Manage app → Settings → Secrets**:
  ```toml
  LLM_PROVIDER = "gemini"
  GEMINI_API_KEY = "your_key_here"
  ```
