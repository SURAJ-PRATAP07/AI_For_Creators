# AI_For_Creators — SPEND IT RIGHT

**EnCode 2027 – Code to Innovate Hackathon** (in association with **Live2.ai**)  
*Designing an AI-Native Way to Plan Creator Campaigns.*

An AI-native marketing campaign planning co-pilot combining real historical YouTube post data, a trained ML performance predictor with calibrated 80% prediction intervals, trend forecasting, anomaly/relevance auditing, multi-agent conflict resolution, and MILP budget optimisation.

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the complete architecture, development rules, and live progress checklist.

---

## Repository Structure

```text
AI_For_Creators/
├── PROJECT_GUIDE.md              # Permanent source of truth & phase checklist
├── requirements.txt              # Python dependencies
├── .env.example                  # API key template (copy to .env locally)
├── scripts/                      # Standalone runnable scripts per phase
│   ├── phase1_collect_data.py    # Real YouTube Data API v3 collector
│   ├── phase1_build_dataset.py   # Clean, anonymise, validate & engineer features
│   └── phase2_train_evaluate.py  # Train, compare, calibrate & save ML models
├── ml/                           # Reusable ML pipeline modules
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── calibration.py
│   ├── evaluation.py
│   ├── train_model.py
│   └── predict.py
├── utils/                        # Config, secret loading & validation guards
│   ├── config.py
│   └── validation.py
├── data/processed/               # Anonymised datasets (CR_001–CR_058) + EDA JSON
├── models/                       # Trained model artifacts & evaluation report
├── tests/                        # Automated pytest suite (incl. leakage test)
└── docs/
    ├── data_sources.md           # Dataset provenance & SIMULATED pricing formula
    └── model_methodology.md      # Measured Phase 2 metrics & honest limitations
```

---

## Quick Start for Teammates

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

Copy `.env.example` → `.env` and add your own API keys (never commit `.env`):
- `YOUTUBE_API_KEY` — only needed if re-running `phase1_collect_data.py` (processed anonymised data is already included).
- `LLM_PROVIDER` (`gemini` or `openai`) + matching API key — needed for Baseline B and Phase 5 LLM features.

### Run Each Phase Independently

```bash
# Run automated tests (leakage prevention, anonymisation, calibration, inference)
python -m pytest -v

# Phase 1 — Rebuild anonymised dataset & 34 leakage-free features (or re-collect via API)
# python scripts/phase1_collect_data.py
python scripts/phase1_build_dataset.py

# Phase 2 — Train, calibrate & evaluate Influencer Intel ML models
python scripts/phase2_train_evaluate.py
# Optional Baseline B (requires LLM API key in .env):
# python scripts/phase2_train_evaluate.py --run-llm-baseline
```

---

## Current Status & Verified Results

- **Phase 0:** Architecture & `PROJECT_GUIDE.md` complete.
- **Phase 1:** **2,739 real YouTube posts** across **58 anonymised creators** (`CR_001`–`CR_058`), 6 categories, 2 formats (`short` vs `video`), 34 strictly lagged pre-publication features. Zero duplicates/null targets/leakage.
- **Phase 2 (`intel-20261229-0517`):** Chronological split (`1,876` train / `402` val / `403` unseen test).
  - **Views:** `RMSE log1p = 1.2425` (**+7.19%** vs recent-avg baseline), `R² = 0.4623`, **80% PI coverage = 80.9%**.
  - **Engagement:** `MAE = 4,259.63` (**+11.98%** vs recent-avg baseline), `RMSE log1p = 1.1130` (**+10.09%**), **80% PI coverage = 83.1%**.
  - Simulated sponsorship fees are explicitly labelled `price_source = "SIMULATED"` (`docs/data_sources.md`).
- **Next:** Phase 3 (Trend Scout, Influencer Intel Agent, Campaign Auditor, Conflict Resolution Engine), Phase 4 (MILP Budget Optimiser & Backtest), Phase 5 (LLM + 5-Screen Streamlit SaaS App).

---

## Security & Privacy Rules
- Never commit `.env`, `.streamlit/secrets.toml`, or `data/raw/`.
- All processed creator identities are anonymised (`CR_001`..`CR_058`).
- Every prediction comes from real data and trained models — never hardcoded metrics.
