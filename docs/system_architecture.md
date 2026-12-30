# System Architecture — SPEND IT RIGHT (`AI_For_Creators`)

## 1. End-to-End Runtime Pipeline

```mermaid
flowchart TD
    U["Brand Manager"] --> UI["Streamlit SaaS App (Home.py + 6 pages)"]
    UI --> LP["LLM Goal Parser (llm/goal_parser.py)"]
    LP --> B["Structured CampaignBrief"]
    B --> FS["Cached CSV Feature Store (data/processed/)"]
    FS --> A1["Agent 1: Trend Scout (Statsmodels + Same-Store Growth)"]
    FS --> A2["Agent 2: Influencer Intel (Saved Random Forest Model)"]
    FS --> A3["Agent 3: Campaign Auditor (IsolationForest + TF-IDF)"]
    A1 --> CR["Conflict Resolution & Scoring Engine"]
    A2 --> CR
    A3 --> CR
    CR --> OPT["MILP Budget Optimiser (PuLP / CBC + RSS Intervals)"]
    OPT --> DB["SQLite Run Store (data/spend_it_right.db)"]
    OPT --> EXP["Multi-Turn Grounded LLM Co-Pilot & Explanations"]
    EXP --> UI
    UI -->|"Natural-language budget / objective / exclusion change"| CR
```

## 2. Offline ML Training Pipeline

1. **Collection (`scripts/phase1_collect_data.py`):** Official YouTube Data API v3 (`2,739` raw posts, `58` creators, `718` quota units).
2. **Privacy, Maturity & Anonymisation (`ml/preprocessing.py`, `utils/privacy.py`):** Drops `< 30 day` immature uploads → **`1,862` mature posts, `56` creators** (`CR_001`–`CR_058`), hashes `post_id` with unsaved salt, floors timestamps to the hour, keeps expanded domain-topic tokens, and generates `SIMULATED` view-only INR pricing (`docs/data_sources.md`).
3. **Feature Engineering (`ml/feature_engineering.py`):** **`32` strictly lagged pre-publication features** (`shift(1)` per creator & per `(creator, format)`; snapshot `follower_count` removed to eliminate leakage).
4. **Training & Calibration (`ml/train_model.py`, `ml/calibration.py`):** Chronological `train/val/test` split (**`1,264 / 268 / 274`**), selects best model on validation `RMSE log1p`, calibrates 80% split-conformal intervals strictly on validation residuals (with binomial 95% margin), evaluates Seen vs. Unseen creator generalisation, and benchmarks against Recent Avg & Gemini (`gemini-3.5-flash-lite`, JSON mode).
5. **Backtest (`scripts/phase4_backtest.py`, `ml/time_machine.py`):** **`6` rolling past-only windows**, equal `k = 5` picks comparing `model_rf`, `model_hgb`, `recent_average`, and `most_followed` under strict pre-cutoff `SIMULATED` fees.

## 3. Key Architectural Guarantees
- **No runtime retraining:** `InfluencerIntelPredictor` always loads persisted artifacts from `models/` via module-level `@st.cache_resource`.
- **Zero temporal leakage:** Verified by automated future-target perturbation test (`tests/test_phase1_leakage.py`).
- **Real mathematical optimisation:** PuLP CBC MILP with diminishing returns, optional risk-aversion (`λ`), optional sponsored adjustment factor, **independent-creator RSS campaign intervals**, and breaking-point sensitivity replacements.
- **Grounded multi-turn LLM layer:** Last 6 turns passed as delimited untrusted context (`<manager_message>`, `<recent_history>`) to prevent prompt injection and maintain conversational continuity.
- **Honest labelling:** All simulated creator fees carry `price_source = "SIMULATED"`; anomaly flags use neutral risk-signal wording.
