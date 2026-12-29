# AI_For_Creators — SPEND IT RIGHT

**EnCode 2027 – Code to Innovate Hackathon** (in association with **Live2.ai**)  
*Designing an AI-Native Way to Plan Creator Campaigns.*

An AI-native marketing campaign planning co-pilot built on **real YouTube post data**, a **team-trained ML performance predictor** with calibrated 80% intervals, **3 specialist AI agents**, **multi-agent conflict resolution**, **PuLP MILP budget optimisation**, and a **5-screen Streamlit SaaS application** with conversational replanning.

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the permanent architecture guide and checklist, [`docs/system_architecture.md`](docs/system_architecture.md) for diagrams, [`docs/data_sources.md`](docs/data_sources.md) for dataset provenance, and [`docs/model_methodology.md`](docs/model_methodology.md) for full ML evaluation results.

---

## Quick Start (Local & Teammate Setup)

```bash
git clone https://github.com/SURAJ-PRATAP07/AI_For_Creators.git
cd AI_For_Creators

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` → `.env` and add your keys (never commit `.env`):
- `YOUTUBE_API_KEY` — optional (only if re-collecting data via `scripts/phase1_collect_data.py`).
- `LLM_PROVIDER` (`gemini` or `openai`) + `GEMINI_API_KEY` or `OPENAI_API_KEY` — powers natural-language brief parsing, grounded explanations, and conversational Co-Pilot (explicit deterministic fallbacks activate if omitted).

### Launch the Streamlit App

```bash
streamlit run Home.py
```

### Reproduce Every Phase Independently

```bash
python -m pytest -v                        # Full automated test suite (16 tests incl. leakage)
python scripts/phase1_build_dataset.py     # Phase 1: Anonymised dataset + 34 lagged features
python scripts/phase2_train_evaluate.py    # Phase 2: Train, calibrate & evaluate Influencer Intel
python scripts/phase3_run_agents.py        # Phase 3: 3 specialist agents + Conflict Resolver
python scripts/phase4_run_optimisation.py  # Phase 4: Dynamic MILP scenarios (₹10L, ₹6L, views, low-risk)
python scripts/phase4_backtest.py          # Test 4: Historical backtest vs. Most-Followed Creators
```

---

## Verified Hackathon Evaluation Results

- **Dataset:** **2,739 real public YouTube posts**, **58 anonymised creators** (`CR_001`–`CR_058`), 6 categories, Shorts vs. long-form videos, 0 duplicates / 0 leakage.
- **Test 1 — Chronological Holdout (`n = 403` unseen posts):**
  - Views: `RMSE log1p = 1.2425` (**+7.19%** vs. Recent Avg), `R² = 0.4623`.
  - Engagement: `MAE = 4,259.63` (**+11.98%** vs. Recent Avg), `RMSE log1p = 1.1130` (**+10.09%**).
- **Test 2B — Baseline B vs. Gemini (`gemini-3.5-flash-lite`, `n = 25` identical unseen test posts):**
  - Trained ML MAE **`108,398`** vs. Gemini **`134,214`** (**+19.2% better**) vs. Recent Avg **`138,545`** (**+21.8% better**).
- **Test 3 — 80% Prediction Interval Calibration (Split-Conformal on Val Residuals):**
  - Views: **80.9%** empirical coverage (target 80.0%, err +0.9%).
  - Engagement: **83.1%** empirical coverage (target 80.0%, err +3.1%).
- **Test 4 — Historical Allocation Backtest (`₹10L` budget, strictly pre-test planning):**
  - **SPEND IT RIGHT:** `96,254` realised engagement (**`9,674 / ₹1L`**), `4.67M` views.
  - **Most-Followed Baseline:** `16,120` realised engagement (**`1,612 / ₹1L`**), `0.73M` views.
  - **Lift:** **+500.1% engagement / ₹1L**, **+535.5% views**.
- **Pricing Disclaimer:** All creator sponsorship fees are explicitly labelled **`SIMULATED`** benchmark estimates in INR.

---

## Streamlit Community Cloud Deployment
1. Push repository to GitHub (`SURAJ-PRATAP07/AI_For_Creators`).
2. In Streamlit Community Cloud → **New App** → select `SURAJ-PRATAP07/AI_For_Creators`, branch `main`, main file `Home.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your_key_here"
   ```
4. Deploy and smoke-test all 5 screens on the live URL.
