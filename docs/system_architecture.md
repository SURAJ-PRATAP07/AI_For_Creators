# System Architecture — SPEND IT RIGHT (`AI_For_Creators`)

## 1. End-to-End Runtime Pipeline

```mermaid
flowchart TD
    U["Brand Manager"] --> UI["Streamlit SaaS App (Home.py + 5 pages)"]
    UI --> LP["LLM Goal Parser (llm/goal_parser.py)"]
    LP --> B["Structured CampaignBrief"]
    B --> FS["Data & Feature Store (data/processed/)"]
    FS --> A1["Agent 1: Trend Scout (Statsmodels)"]
    FS --> A2["Agent 2: Influencer Intel (Saved ML Model)"]
    FS --> A3["Agent 3: Campaign Auditor (IsolationForest + TF-IDF)"]
    A1 --> CR["Conflict Resolution & Scoring Engine"]
    A2 --> CR
    A3 --> CR
    CR --> OPT["MILP Budget Optimiser (PuLP / CBC)"]
    OPT --> DB["SQLite Run Store (data/spend_it_right.db)"]
    OPT --> EXP["Grounded LLM Explanation & Co-Pilot"]
    EXP --> UI
    UI -->|"Natural-language budget / objective / exclusion change"| CR
```

## 2. Offline ML Training Pipeline

1. **Collection (`scripts/phase1_collect_data.py`):** Official YouTube Data API v3 (`2,739` real posts, `58` creators, `718` quota units).
2. **Preprocessing & Anonymisation (`ml/preprocessing.py`):** Strips raw IDs/URLs → `CR_001`–`CR_058`, generates `SIMULATED` INR creator pricing table (`docs/data_sources.md`).
3. **Feature Engineering (`ml/feature_engineering.py`):** 34 strictly lagged pre-publication features (`shift(1)` per creator & per `(creator, format)`).
4. **Training & Calibration (`ml/train_model.py`, `ml/calibration.py`):** Chronological `train/val/test` split (`1,876 / 402 / 403`), selects best model on validation `RMSE log1p`, calibrates 80% split-conformal intervals strictly on validation residuals, benchmarks against Recent Avg & Gemini (`gemini-3.5-flash-lite`).
5. **Backtest (`scripts/phase4_backtest.py`):** Strictly pre-test multi-agent MILP plan vs. Most-Followed Creators evaluated on real unseen test-period posts.

## 3. Key Architectural Guarantees
- **No runtime retraining:** `InfluencerIntelPredictor` always loads persisted artifacts from `models/`.
- **Zero temporal leakage:** Verified by automated future-target perturbation test (`tests/test_phase1_leakage.py`).
- **Real mathematical optimisation:** Every budget/objective/risk/exclusion change genuinely re-solves PuLP CBC MILP — never proportional scaling.
- **Grounded LLM layer:** Explanations and Co-Pilot receive read-only JSON of real stored records and cannot invent creator numbers.
- **Honest labelling:** All simulated creator fees carry `price_source = "SIMULATED"`; anomaly flags use neutral risk-signal wording.
